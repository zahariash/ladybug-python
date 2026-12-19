#include "include/py_query_result.h"

#include <cerrno>
#include <string>

#include "cached_import/py_cached_import.h"
#include "common/arrow/arrow_converter.h"
#include "common/arrow/arrow_row_batch.h"
#include "common/constants.h"
#include "common/exception/not_implemented.h"
#include "common/exception/runtime.h"
#include "common/types/uuid.h"
#include "common/types/value/nested.h"
#include "common/types/value/node.h"
#include "common/types/value/rel.h"
#include "datetime.h" // python lib
#include "include/py_query_result_converter.h"
#include "main/query_result/arrow_query_result.h"

using namespace lbug::common;
using lbug::importCache;

#define PyDateTimeTZ_FromDateAndTime(year, month, day, hour, min, sec, usec, timezone)             \
    PyDateTimeAPI->DateTime_FromDateAndTime(year, month, day, hour, min, sec, usec, timezone,      \
        PyDateTimeAPI->DateTimeType)

void PyQueryResult::initialize(py::handle& m) {
    py::class_<PyQueryResult>(m, "result")
        .def("hasNext", &PyQueryResult::hasNext)
        .def("getNext", &PyQueryResult::getNext)
        .def("hasNextQueryResult", &PyQueryResult::hasNextQueryResult)
        .def("getNextQueryResult", &PyQueryResult::getNextQueryResult)
        .def("close", &PyQueryResult::close)
        .def("getAsDF", &PyQueryResult::getAsDF)
        .def("getAsArrow", &PyQueryResult::getAsArrow)
        .def("getCSR", &PyQueryResult::getCSR)
        .def("getColumnNames", &PyQueryResult::getColumnNames)
        .def("getColumnDataTypes", &PyQueryResult::getColumnDataTypes)
        .def("resetIterator", &PyQueryResult::resetIterator)
        .def("isSuccess", &PyQueryResult::isSuccess)
        .def("getErrorMessage", &PyQueryResult::getErrorMessage)
        .def("getCompilingTime", &PyQueryResult::getCompilingTime)
        .def("getExecutionTime", &PyQueryResult::getExecutionTime)
        .def("getNumTuples", &PyQueryResult::getNumTuples);
    // PyDateTime_IMPORT is a macro that must be invoked before calling any other
    // cpython datetime macros. One could also invoke this in a separate function
    // like constructor. See https://docs.python.org/3/c-api/datetime.html for
    // details.
    PyDateTime_IMPORT;
}

PyQueryResult::~PyQueryResult() {
    close();
}

PyQueryResultState& PyQueryResult::refState() const {
    if (state == nullptr) {
        throw RuntimeException("Query result is closed.");
    }
    state->ref();
    if (state->inUse.load()) {
        throw RuntimeException("Query result is in use by another thread.");
    }
    return *state;
}

bool PyQueryResult::hasNext() {
    return refState().ref().hasNext();
}

py::list PyQueryResult::getNext() {
    auto tuple = refState().ref().getNext();
    py::tuple result(tuple->len());
    for (auto i = 0u; i < tuple->len(); ++i) {
        result[i] = convertValueToPyObject(*tuple->getValue(i));
    }
    return result;
}

bool PyQueryResult::hasNextQueryResult() {
    return refState().ref().hasNextQueryResult();
}

namespace {

// Marks the result in use for a call that reads it with the GIL released. With the GIL held,
// refState() has already refused a second caller, so the exchange only decides without it.
class ResultInUse {
public:
    explicit ResultInUse(PyQueryResultState& state) : state{state} {
        if (state.inUse.exchange(true)) {
            throw RuntimeException("Query result is in use by another thread.");
        }
    }
    ~ResultInUse() { state.inUse.store(false); }
    DELETE_COPY_AND_MOVE(ResultInUse);

private:
    PyQueryResultState& state;
};

} // namespace

std::unique_ptr<PyQueryResult> PyQueryResult::getNextQueryResult() {
    auto& stateRef = refState();
    auto nextQueryResult = stateRef.ref().getNextQueryResult();
    auto pyQueryResult = std::make_unique<PyQueryResult>();
    pyQueryResult->state = std::make_shared<PyQueryResultState>();
    pyQueryResult->state->connection = stateRef.connection;
    pyQueryResult->state->parent = state;
    pyQueryResult->state->borrowed = nextQueryResult;
    return pyQueryResult;
}

void PyQueryResult::close() {
    // Note: Python does not guarantee objects to be deleted in the reverse order.
    // Therefore, we expose close() interface so that users can explicitly call
    // close() and ensure that QueryResult is destroyed before Database.
    state.reset();
}

namespace {

py::object importCSRArrowArray(lbug::main::ArrowQueryResult::CSRArrowArray& array) {
    auto arrayImportFunc = importCache->pyarrow.lib.Array._import_from_c();
    return arrayImportFunc((std::uint64_t)&array.array, (std::uint64_t)&array.schema);
}

py::dict buildCSRResult(lbug::main::ArrowQueryResult::CSRArrowArrays arrays) {
    py::dict result;
    result["indptr"] = importCSRArrowArray(arrays.indptr);
    result["indices"] = importCSRArrowArray(arrays.indices);
    if (arrays.edgeIDs.has_value()) {
        result["edge_ids"] = importCSRArrowArray(*arrays.edgeIDs);
    } else {
        result["edge_ids"] = py::none();
    }
    return result;
}

} // namespace

// The Arrow C stream interface, as the Arrow specification defines it.
#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE
struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream*, struct ArrowSchema* out);
    int (*get_next)(struct ArrowArrayStream*, struct ArrowArray* out);
    const char* (*get_last_error)(struct ArrowArrayStream*);
    void (*release)(struct ArrowArrayStream*);
    void* private_data;
};
#endif

namespace {

// Serves batches built in advance. pyarrow calls the stream without the GIL and may release it
// on any thread, so this must never hold Python objects.
struct BatchStreamData {
    std::unique_ptr<ArrowSchema> schema;
    std::vector<ArrowArray> arrays;
    size_t next = 0;

    ~BatchStreamData() {
        if (schema != nullptr && schema->release != nullptr) {
            schema->release(schema.get());
        }
        for (auto i = next; i < arrays.size(); i++) {
            if (arrays[i].release != nullptr) {
                arrays[i].release(&arrays[i]);
            }
        }
    }
};

// pyarrow asks for the schema once, when it imports the stream.
int batchStreamGetSchema(ArrowArrayStream* stream, ArrowSchema* out) {
    auto* data = static_cast<BatchStreamData*>(stream->private_data);
    if (data->schema->release == nullptr) {
        return EINVAL;
    }
    *out = *data->schema;
    data->schema->release = nullptr;
    return 0;
}

int batchStreamGetNext(ArrowArrayStream* stream, ArrowArray* out) {
    auto* data = static_cast<BatchStreamData*>(stream->private_data);
    if (data->next == data->arrays.size()) {
        out->release = nullptr;
        return 0;
    }
    *out = data->arrays[data->next];
    data->arrays[data->next].release = nullptr;
    data->next++;
    return 0;
}

const char* batchStreamGetLastError(ArrowArrayStream* /*stream*/) {
    return nullptr;
}

void batchStreamRelease(ArrowArrayStream* stream) {
    delete static_cast<BatchStreamData*>(stream->private_data);
    stream->release = nullptr;
}

// Builds every batch with the GIL released, then hands them to pyarrow in one
// import, so another Python thread waits for the GIL once rather than per batch.
py::object exportArrowTable(QueryResult& queryResult, const std::vector<LogicalType>& types,
    const std::vector<std::string>& names, std::int64_t chunkSize, bool fallbackExtensionTypes) {
    auto data = std::make_unique<BatchStreamData>();
    {
        py::gil_scoped_release release;
        while (queryResult.hasNext()) {
            ArrowRowBatch rowBatch(types, chunkSize, fallbackExtensionTypes);
            for (std::int64_t rows = 0; rows < chunkSize && queryResult.hasNext(); rows++) {
                rowBatch.append(*queryResult.getNext());
            }
            auto array = rowBatch.toArray(types);
            try {
                data->arrays.push_back(array);
            } catch (...) {
                if (array.release != nullptr) {
                    array.release(&array);
                }
                throw;
            }
        }
        // Built here rather than in get_schema, so a type Arrow can't represent raises as before.
        data->schema = ArrowConverter::toArrowSchema(types, names, fallbackExtensionTypes);
    }
    auto readerImportFunc = importCache->pyarrow.lib.RecordBatchReader._import_from_c();
    ArrowArrayStream stream{batchStreamGetSchema, batchStreamGetNext, batchStreamGetLastError,
        batchStreamRelease, data.release()};
    py::object reader;
    try {
        reader = readerImportFunc((std::uint64_t)&stream);
    } catch (...) {
        // pyarrow takes the stream over by clearing its release callback; free it if it didn't.
        if (stream.release != nullptr) {
            stream.release(&stream);
        }
        throw;
    }
    return reader.attr("read_all")();
}

} // namespace

// PyDate_FromDate, PyDateTime_FromDateAndTime and
// PyDateTimeAPI->DateTime_FromDateAndTime each return a *new* reference.
// py::cast<py::object>(PyObject*) treats the pointer as borrowed and adds its
// own reference, leaking the original. Steal the new reference instead, and
// propagate the Python error if construction failed (returns nullptr). NOLINTNEXTLINE
static py::object stealNewReference(PyObject* object) {
    if (object == nullptr) {
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::object>(object);
}

static py::object converTimestampToPyObject(timestamp_t& timestamp) {
    int32_t year = 0, month = 0, day = 0, hour = 0, min = 0, sec = 0, micros = 0;
    date_t date;
    dtime_t time;
    Timestamp::convert(timestamp, date, time);
    Date::convert(date, year, month, day);
    Time::convert(time, hour, min, sec, micros);
    return stealNewReference(PyDateTime_FromDateAndTime(year, month, day, hour, min, sec, micros));
}

py::object PyQueryResult::convertValueToPyObject(const Value& value) {
    if (value.isNull()) {
        return py::none();
    }
    const auto& dataType = value.getDataType();
    switch (dataType.getLogicalTypeID()) {
    case LogicalTypeID::BOOL: {
        return py::cast(value.getValue<bool>());
    }
    case LogicalTypeID::INT8: {
        return py::cast(value.getValue<int8_t>());
    }
    case LogicalTypeID::INT16: {
        return py::cast(value.getValue<int16_t>());
    }
    case LogicalTypeID::INT32: {
        return py::cast(value.getValue<int32_t>());
    }
    case LogicalTypeID::INT64:
    case LogicalTypeID::SERIAL: {
        return py::cast(value.getValue<int64_t>());
    }
    case LogicalTypeID::UINT8: {
        return py::cast(value.getValue<uint8_t>());
    }
    case LogicalTypeID::UINT16: {
        return py::cast(value.getValue<uint16_t>());
    }
    case LogicalTypeID::UINT32: {
        return py::cast(value.getValue<uint32_t>());
    }
    case LogicalTypeID::UINT64: {
        return py::cast(value.getValue<uint64_t>());
    }
    case LogicalTypeID::INT128: {
        lbug::common::int128_t result = value.getValue<lbug::common::int128_t>();
        std::string int128_string = lbug::common::Int128_t::toString(result);

        auto Decimal = importCache->decimal.Decimal();
        py::object largeInt = Decimal(int128_string);
        return largeInt;
    }
    case LogicalTypeID::FLOAT: {
        return py::cast(value.getValue<float>());
    }
    case LogicalTypeID::DOUBLE: {
        return py::cast(value.getValue<double>());
    }
    case LogicalTypeID::DECIMAL: {
        auto Decimal = importCache->decimal.Decimal();
        return Decimal(value.toString());
    }
    case LogicalTypeID::STRING:
    case LogicalTypeID::JSON: {
        return py::cast(value.getValue<std::string>());
    }
    case LogicalTypeID::BLOB: {
        auto blobStr = value.getValue<std::string>();
        auto blobBytesArray = blobStr.c_str();
        return py::bytes(blobBytesArray, blobStr.size());
    }
    case LogicalTypeID::UUID: {
        lbug::common::int128_t result = value.getValue<lbug::common::int128_t>();
        std::string uuidString = lbug::common::UUID::toString(result);
        auto UUID = importCache->uuid.UUID();
        return UUID(uuidString);
    }
    case LogicalTypeID::DATE: {
        auto dateVal = value.getValue<date_t>();
        int32_t year = 0, month = 0, day = 0;
        Date::convert(dateVal, year, month, day);
        return stealNewReference(PyDate_FromDate(year, month, day));
    }
    case LogicalTypeID::TIMESTAMP: {
        auto timestampVal = value.getValue<timestamp_t>();
        return converTimestampToPyObject(timestampVal);
    }
    case LogicalTypeID::TIMESTAMP_TZ: {
        auto timestampVal = value.getValue<timestamp_tz_t>();
        int32_t year = 0, month = 0, day = 0, hour = 0, min = 0, sec = 0, micros = 0;
        date_t date;
        dtime_t time;
        Timestamp::convert(timestampVal, date, time);
        Date::convert(date, year, month, day);
        Time::convert(time, hour, min, sec, micros);

        return stealNewReference(PyDateTimeTZ_FromDateAndTime(year, month, day, hour, min, sec,
            micros, PyDateTime_TimeZone_UTC));
    }
    case LogicalTypeID::TIMESTAMP_NS: {
        timestamp_t timestampVal =
            Timestamp::fromEpochNanoSeconds(value.getValue<timestamp_ns_t>().value);
        return converTimestampToPyObject(timestampVal);
    }
    case LogicalTypeID::TIMESTAMP_MS: {
        timestamp_t timestampVal =
            Timestamp::fromEpochMilliSeconds(value.getValue<timestamp_ms_t>().value);
        return converTimestampToPyObject(timestampVal);
    }
    case LogicalTypeID::TIMESTAMP_SEC: {
        timestamp_t timestampVal =
            Timestamp::fromEpochSeconds(value.getValue<timestamp_sec_t>().value);
        return converTimestampToPyObject(timestampVal);
    }
    case LogicalTypeID::INTERVAL: {
        auto intervalVal = value.getValue<interval_t>();
        auto years = intervalVal.months / Interval::MONTHS_PER_YEAR;
        auto months = intervalVal.months % Interval::MONTHS_PER_YEAR;
        auto days = years * Interval::DAYS_PER_YEAR + months * Interval::DAYS_PER_MONTH +
                    intervalVal.days;

        return py::cast<py::object>(importCache->datetime.timedelta()(py::arg("days") = days,
            py::arg("microseconds") = intervalVal.micros));
    }
    case LogicalTypeID::LIST:
    case LogicalTypeID::ARRAY: {
        py::list list;
        for (auto i = 0u; i < NestedVal::getChildrenSize(&value); ++i) {
            list.append(convertValueToPyObject(*NestedVal::getChildVal(&value, i)));
        }
        return list;
    }
    case LogicalTypeID::MAP: {
        py::dict dict;
        for (auto i = 0u; i < NestedVal::getChildrenSize(&value); ++i) {
            auto childVal = NestedVal::getChildVal(&value, i);
            auto k = convertValueToPyObject(*NestedVal::getChildVal(childVal, 0));
            auto v = convertValueToPyObject(*NestedVal::getChildVal(childVal, 1));
            dict[std::move(k)] = std::move(v);
        }
        return dict;
    }
    case LogicalTypeID::UNION: {
        return convertValueToPyObject(*NestedVal::getChildVal(&value, 0 /* idx */));
    }
    case LogicalTypeID::STRUCT: {
        auto fieldNames = StructType::getFieldNames(dataType);
        py::dict dict;
        for (auto i = 0u; i < NestedVal::getChildrenSize(&value); ++i) {
            auto key = py::str(fieldNames[i]);
            auto val = convertValueToPyObject(*NestedVal::getChildVal(&value, i));
            dict[key] = val;
        }
        return dict;
    }
    case LogicalTypeID::RECURSIVE_REL: {
        py::dict dict;
        dict[InternalKeyword::NODES] = convertValueToPyObject(*NestedVal::getChildVal(&value, 0));
        dict[InternalKeyword::RELS] = convertValueToPyObject(*NestedVal::getChildVal(&value, 1));
        return dict;
    }
    case LogicalTypeID::NODE: {
        py::dict dict;
        auto nodeIdVal = NodeVal::getNodeIDVal(&value);
        dict[InternalKeyword::ID] = nodeIdVal ? convertValueToPyObject(*nodeIdVal) : py::none();
        auto labelVal = NodeVal::getLabelVal(&value);
        dict[InternalKeyword::LABEL] = labelVal ? convertValueToPyObject(*labelVal) : py::none();
        auto numProperties = NodeVal::getNumProperties(&value);
        for (auto i = 0u; i < numProperties; ++i) {
            auto key = py::str(NodeVal::getPropertyName(&value, i));
            auto val = convertValueToPyObject(*NodeVal::getPropertyVal(&value, i));
            dict[key] = val;
        }
        return dict;
    }
    case LogicalTypeID::REL: {
        py::dict dict;
        auto srcIdVal = RelVal::getSrcNodeIDVal(&value);
        dict[InternalKeyword::SRC] = srcIdVal ? convertValueToPyObject(*srcIdVal) : py::none();
        auto dstIdVal = RelVal::getDstNodeIDVal(&value);
        dict[InternalKeyword::DST] = dstIdVal ? convertValueToPyObject(*dstIdVal) : py::none();
        auto labelVal = RelVal::getLabelVal(&value);
        dict[InternalKeyword::LABEL] = labelVal ? convertValueToPyObject(*labelVal) : py::none();
        auto internalIdVal = RelVal::getIDVal(&value);
        dict[InternalKeyword::ID] =
            internalIdVal ? convertValueToPyObject(*internalIdVal) : py::none();
        auto numProperties = RelVal::getNumProperties(&value);
        for (auto i = 0u; i < numProperties; ++i) {
            auto key = py::str(RelVal::getPropertyName(&value, i));
            auto val = convertValueToPyObject(*RelVal::getPropertyVal(&value, i));
            dict[key] = val;
        }
        return dict;
    }
    case LogicalTypeID::INTERNAL_ID: {
        return convertNodeIdToPyDict(value.getValue<nodeID_t>());
    }

    default:
        throw NotImplementedException("Unsupported type: " + dataType.toString());
    }
}

// Not a call_guard: the result state is pinned before the GIL is released, and the numpy arrays
// and the DataFrame are built with it held.
py::object PyQueryResult::getAsDF() {
    // Keeps the result alive while the GIL is released, even if another thread closes it.
    auto keepAlive = state;
    auto& queryResult = refState().ref();
    ResultInUse inUse(*keepAlive);
    return QueryResultConverter(&queryResult).toDF();
}

// Not a call_guard: the result state is pinned before the GIL is released, and the batches are
// handed to pyarrow after it is reacquired.
lbug::pyarrow::Table PyQueryResult::getAsArrow(std::int64_t chunkSize,
    bool fallbackExtensionTypes) {
    // Keeps the result alive while the GIL is released, even if another thread closes it.
    auto keepAlive = state;
    auto& queryResult = refState().ref();
    ResultInUse inUse(*keepAlive);
    if (queryResult.getType() == QueryResultType::ARROW) {
        auto types = queryResult.getColumnDataTypes();
        auto names = queryResult.getColumnNames();
        py::list batches;
        auto batchImportFunc = importCache->pyarrow.lib.RecordBatch._import_from_c();
        while (queryResult.hasNextArrowChunk()) {
            auto data = queryResult.getNextArrowChunk(chunkSize);
            auto schema = ArrowConverter::toArrowSchema(types, names, fallbackExtensionTypes);
            batches.append(batchImportFunc((std::uint64_t)data.get(), (std::uint64_t)schema.get()));
        }
        auto schema = ArrowConverter::toArrowSchema(types, names, fallbackExtensionTypes);
        auto fromBatchesFunc = importCache->pyarrow.lib.Table.from_batches();
        auto schemaImportFunc = importCache->pyarrow.lib.Schema._import_from_c();
        auto schemaObj = schemaImportFunc((std::uint64_t)schema.get());
        return py::cast<lbug::pyarrow::Table>(fromBatchesFunc(batches, schemaObj));
    }
    return py::cast<lbug::pyarrow::Table>(
        exportArrowTable(queryResult, queryResult.getColumnDataTypes(),
            queryResult.getColumnNames(), chunkSize, fallbackExtensionTypes));
}

py::dict PyQueryResult::getCSR() {
    auto& queryResult = refState().ref();
    if (auto* arrowQueryResult = dynamic_cast<lbug::main::ArrowQueryResult*>(&queryResult);
        arrowQueryResult != nullptr && arrowQueryResult->hasCSRMetadata()) {
        return buildCSRResult(arrowQueryResult->getCSRArrowArrays());
    }
    throw RuntimeException("CSR export is only supported for Arrow query results "
                           "with native CSR metadata.");
}

py::list PyQueryResult::getColumnDataTypes() {
    auto columnDataTypes = refState().ref().getColumnDataTypes();
    py::tuple result(columnDataTypes.size());
    for (auto i = 0u; i < columnDataTypes.size(); ++i) {
        result[i] = py::cast(columnDataTypes[i].toString());
    }
    return result;
}

py::list PyQueryResult::getColumnNames() {
    auto columnNames = refState().ref().getColumnNames();
    py::tuple result(columnNames.size());
    for (auto i = 0u; i < columnNames.size(); ++i) {
        result[i] = py::cast(columnNames[i]);
    }
    return result;
}

void PyQueryResult::resetIterator() {
    refState().ref().resetIterator();
}

bool PyQueryResult::isSuccess() const {
    return refState().ref().isSuccess();
}

std::string PyQueryResult::getErrorMessage() const {
    return refState().ref().getErrorMessage();
}

py::dict PyQueryResult::convertNodeIdToPyDict(const nodeID_t& nodeId) {
    py::dict idDict;
    idDict["offset"] = py::cast(nodeId.offset);
    idDict["table"] = py::cast(nodeId.tableID);
    return idDict;
}

double PyQueryResult::getExecutionTime() {
    return refState().ref().getQuerySummary()->getExecutionTime();
}

double PyQueryResult::getCompilingTime() {
    return refState().ref().getQuerySummary()->getCompilingTime();
}

size_t PyQueryResult::getNumTuples() {
    return refState().ref().getNumTuples();
}
