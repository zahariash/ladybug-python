#include "include/py_query_result_converter.h"

#include <algorithm>

#include "cached_import/py_cached_import.h"
#include "common/types/value/value.h"
#include "include/py_query_result.h"

using namespace lbug::common;
using namespace lbug;

NPArrayWrapper::NPArrayWrapper(const LogicalType& type, uint64_t numFlatTuple)
    : type{type.copy()}, numElements{0} {
    data = py::array(convertToArrayType(type), numFlatTuple);
    dataBuffer = (uint8_t*)data.mutable_data();
    pythonObjects = data.dtype().kind() == 'O';
    mask = py::array(py::dtype("bool"), numFlatTuple);
    maskBuffer = (uint8_t*)mask.mutable_data();
}

void NPArrayWrapper::appendElement(Value* value) {
    maskBuffer[numElements] = value->isNull();
    if (!value->isNull()) {
        switch (type.getLogicalTypeID()) {
        case LogicalTypeID::BOOL: {
            ((uint8_t*)dataBuffer)[numElements] = value->getValue<bool>();
        } break;
        case LogicalTypeID::INT128: {
            Int128_t::tryCast(value->getValue<int128_t>(), ((double*)dataBuffer)[numElements]);
        } break;
        case LogicalTypeID::SERIAL:
        case LogicalTypeID::INT64: {
            ((int64_t*)dataBuffer)[numElements] = value->getValue<int64_t>();
        } break;
        case LogicalTypeID::INT32: {
            ((int32_t*)dataBuffer)[numElements] = value->getValue<int32_t>();
        } break;
        case LogicalTypeID::INT16: {
            ((int16_t*)dataBuffer)[numElements] = value->getValue<int16_t>();
        } break;
        case LogicalTypeID::INT8: {
            ((int8_t*)dataBuffer)[numElements] = value->getValue<int8_t>();
        } break;
        case LogicalTypeID::UINT64: {
            ((uint64_t*)dataBuffer)[numElements] = value->getValue<uint64_t>();
        } break;
        case LogicalTypeID::UINT32: {
            ((uint32_t*)dataBuffer)[numElements] = value->getValue<uint32_t>();
        } break;
        case LogicalTypeID::UINT16: {
            ((uint16_t*)dataBuffer)[numElements] = value->getValue<uint16_t>();
        } break;
        case LogicalTypeID::UINT8: {
            ((uint8_t*)dataBuffer)[numElements] = value->getValue<uint8_t>();
        } break;
        case LogicalTypeID::DOUBLE: {
            ((double*)dataBuffer)[numElements] = value->getValue<double>();
        } break;
        case LogicalTypeID::FLOAT: {
            ((float*)dataBuffer)[numElements] = value->getValue<float>();
        } break;
        case LogicalTypeID::DATE: {
            ((int64_t*)dataBuffer)[numElements] =
                Date::getEpochNanoSeconds(value->getValue<date_t>()) / Interval::NANOS_PER_MICRO;
        } break;
        case LogicalTypeID::TIMESTAMP: {
            ((int64_t*)dataBuffer)[numElements] = value->getValue<timestamp_t>().value;
        } break;
        case LogicalTypeID::TIMESTAMP_TZ: {
            ((int64_t*)dataBuffer)[numElements] = value->getValue<timestamp_tz_t>().value;
        } break;
        case LogicalTypeID::TIMESTAMP_NS: {
            ((int64_t*)dataBuffer)[numElements] = value->getValue<timestamp_ns_t>().value;
        } break;
        case LogicalTypeID::TIMESTAMP_MS: {
            ((int64_t*)dataBuffer)[numElements] = value->getValue<timestamp_ms_t>().value;
        } break;
        case LogicalTypeID::TIMESTAMP_SEC: {
            ((int64_t*)dataBuffer)[numElements] = value->getValue<timestamp_sec_t>().value;
        } break;
        case LogicalTypeID::INTERVAL: {
            ((int64_t*)dataBuffer)[numElements] =
                Interval::getNanoseconds(value->getValue<interval_t>());
        } break;
        case LogicalTypeID::JSON:
        case LogicalTypeID::STRING: {
            ((py::str*)dataBuffer)[numElements] = py::str(value->strVal);
        } break;
        case LogicalTypeID::BLOB: {
            ((py::bytes*)dataBuffer)[numElements] = PyQueryResult::convertValueToPyObject(*value);
        } break;
        case LogicalTypeID::DECIMAL:
        case LogicalTypeID::UUID:
        case LogicalTypeID::UNION:
        case LogicalTypeID::MAP:
        case LogicalTypeID::STRUCT:
        case LogicalTypeID::NODE:
        case LogicalTypeID::REL: {
            ((py::object*)dataBuffer)[numElements] = PyQueryResult::convertValueToPyObject(*value);
        } break;
        case LogicalTypeID::ARRAY:
        case LogicalTypeID::LIST: {
            ((py::list*)dataBuffer)[numElements] = PyQueryResult::convertValueToPyObject(*value);
        } break;
        case LogicalTypeID::RECURSIVE_REL: {
            ((py::dict*)dataBuffer)[numElements] = PyQueryResult::convertValueToPyObject(*value);
        } break;
        default: {
            UNREACHABLE_CODE;
        }
        }
    }
    numElements++;
}

void NPArrayWrapper::appendString(std::optional<std::string_view> value) {
    maskBuffer[numElements] = !value.has_value();
    if (value.has_value()) {
        ((py::str*)dataBuffer)[numElements] = py::str(value->data(), value->size());
    }
    numElements++;
}

bool NPArrayWrapper::holdsStrings() const {
    auto typeID = type.getLogicalTypeID();
    return typeID == LogicalTypeID::STRING || typeID == LogicalTypeID::JSON;
}

bool NPArrayWrapper::holdsPythonObjects() const {
    return pythonObjects;
}

// A type mapped to a dtype other than object is read without the GIL (fillReleasingGil), so its
// appendElement case must not touch Python objects.
py::dtype NPArrayWrapper::convertToArrayType(const LogicalType& type) {
    std::string dtype;
    switch (type.getLogicalTypeID()) {
    case LogicalTypeID::INT128: {
        dtype = "float64";
    } break;
    case LogicalTypeID::SERIAL:
    case LogicalTypeID::INT64: {
        dtype = "int64";
    } break;
    case LogicalTypeID::INT32: {
        dtype = "int32";
    } break;
    case LogicalTypeID::INT16: {
        dtype = "int16";
    } break;
    case LogicalTypeID::INT8: {
        dtype = "int8";
    } break;
    case LogicalTypeID::UINT64: {
        dtype = "uint64";
    } break;
    case LogicalTypeID::UINT32: {
        dtype = "uint32";
    } break;
    case LogicalTypeID::UINT16: {
        dtype = "uint16";
    } break;
    case LogicalTypeID::UINT8: {
        dtype = "uint8";
    } break;
    case LogicalTypeID::DOUBLE: {
        dtype = "float64";
    } break;
    case LogicalTypeID::FLOAT: {
        dtype = "float32";
    } break;
    case LogicalTypeID::BOOL: {
        dtype = "bool";
    } break;
    case LogicalTypeID::DATE:
    case LogicalTypeID::TIMESTAMP_TZ:
    case LogicalTypeID::TIMESTAMP: {
        dtype = "datetime64[us]";
    } break;
    case LogicalTypeID::TIMESTAMP_NS: {
        dtype = "datetime64[ns]";
    } break;
    case LogicalTypeID::TIMESTAMP_MS: {
        dtype = "datetime64[ms]";
    } break;
    case LogicalTypeID::TIMESTAMP_SEC: {
        dtype = "datetime64[s]";
    } break;
    case LogicalTypeID::INTERVAL: {
        dtype = "timedelta64[ns]";
    } break;
    case LogicalTypeID::JSON:
    case LogicalTypeID::DECIMAL:
    case LogicalTypeID::UNION:
    case LogicalTypeID::BLOB:
    case LogicalTypeID::UUID:
    case LogicalTypeID::STRUCT:
    case LogicalTypeID::NODE:
    case LogicalTypeID::REL:
    case LogicalTypeID::LIST:
    case LogicalTypeID::ARRAY:
    case LogicalTypeID::STRING:
    case LogicalTypeID::MAP:
    case LogicalTypeID::RECURSIVE_REL: {
        dtype = "object";
    } break;
    default: {
        UNREACHABLE_CODE;
    }
    }
    return py::dtype(dtype);
}

QueryResultConverter::QueryResultConverter(QueryResult* queryResult) : queryResult{queryResult} {
    for (auto& type : queryResult->getColumnDataTypes()) {
        columns.emplace_back(std::make_unique<NPArrayWrapper>(type, queryResult->getNumTuples()));
    }
}

// Numbers, dates and bools go straight into the numpy buffers without the GIL. Strings are
// copied out and turned into Python strings with the GIL once STRING_BATCH_BYTES of them are
// buffered, which bounds both the extra memory and how long each handoff holds the GIL; results
// without strings hand the GIL back once. Smaller batches wait for the GIL more often when
// another thread is busy, larger ones hold it longer per handoff.
static constexpr uint64_t STRING_BATCH_BYTES = 16 * 1024 * 1024;
// Creating a Python string costs per string as well as per byte, so each string also counts as
// this many bytes towards a batch.
static constexpr uint64_t STRING_CELL_BYTES = 40;

namespace {

// One column's strings from a batch of rows, kept in one buffer so that buffering them allocates
// and frees nothing per string.
struct StringBatch {
    std::string bytes;
    std::vector<uint64_t> ends;
    std::vector<uint8_t> nulls;

    void reserve(uint64_t numStrings) {
        ends.reserve(numStrings);
        nulls.reserve(numStrings);
    }

    // Returns what the string counts towards the batch.
    uint64_t append(const Value& value) {
        auto isNull = value.isNull();
        nulls.push_back(isNull);
        if (!isNull) {
            bytes += value.strVal;
        }
        ends.push_back(bytes.size());
        return STRING_CELL_BYTES + (isNull ? 0 : value.strVal.size());
    }

    void flushTo(NPArrayWrapper& column) {
        uint64_t start = 0;
        for (uint64_t i = 0; i < ends.size(); i++) {
            if (nulls[i]) {
                column.appendString(std::nullopt);
            } else {
                column.appendString(std::string_view(bytes.data() + start, ends[i] - start));
            }
            start = ends[i];
        }
        bytes.clear();
        ends.clear();
        nulls.clear();
    }
};

} // namespace

void QueryResultConverter::fillReleasingGil() {
    std::vector<StringBatch> strings(columns.size());
    uint64_t numStringColumns = std::count_if(columns.begin(), columns.end(),
        [](const auto& column) { return column->holdsStrings(); });
    if (numStringColumns > 0) {
        // A batch ends at the row that takes it to STRING_BATCH_BYTES, so it has at most this
        // many rows and these vectors never reallocate.
        auto maxRowsPerBatch = std::min<uint64_t>(queryResult->getNumTuples(),
            STRING_BATCH_BYTES / (STRING_CELL_BYTES * numStringColumns) + 1);
        for (auto i = 0u; i < columns.size(); i++) {
            if (columns[i]->holdsStrings()) {
                strings[i].reserve(maxRowsPerBatch);
            }
        }
    }
    auto done = false;
    while (!done) {
        uint64_t bufferedBytes = 0;
        {
            py::gil_scoped_release release;
            while (bufferedBytes < STRING_BATCH_BYTES) {
                if (!queryResult->hasNext()) {
                    done = true;
                    break;
                }
                auto flatTuple = queryResult->getNext();
                for (auto i = 0u; i < columns.size(); i++) {
                    auto* value = flatTuple->getValue(i);
                    if (columns[i]->holdsStrings()) {
                        bufferedBytes += strings[i].append(*value);
                    } else {
                        columns[i]->appendElement(value);
                    }
                }
            }
        }
        for (auto i = 0u; i < columns.size(); i++) {
            strings[i].flushTo(*columns[i]);
        }
    }
}

py::object QueryResultConverter::toDF() {
    queryResult->resetIterator();
    auto readWithoutGil = std::none_of(columns.begin(), columns.end(),
        [](const auto& column) { return column->holdsPythonObjects() && !column->holdsStrings(); });
    if (readWithoutGil) {
        fillReleasingGil();
    } else {
        // Nodes, lists, structs and the like are converted straight from the result: copying
        // them out to convert later would cost more than the GIL time it frees.
        while (queryResult->hasNext()) {
            auto flatTuple = queryResult->getNext();
            for (auto i = 0u; i < columns.size(); i++) {
                columns[i]->appendElement(flatTuple->getValue(i));
            }
        }
    }
    py::dict result;
    auto colNames = queryResult->getColumnNames();

    auto maskedArray = importCache->numpyma.masked_array();
    auto fromDict = importCache->pandas.DataFrame.from_dict();

    for (auto i = 0u; i < colNames.size(); i++) {
        result[colNames[i].c_str()] = maskedArray(columns[i]->data, columns[i]->mask);
    }
    return fromDict(result);
}
