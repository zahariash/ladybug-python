#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "main/lbug.h"
#include "pybind_include.h"

using lbug::common::LogicalType;
using lbug::common::Value;

struct NPArrayWrapper {

public:
    NPArrayWrapper(const LogicalType& type, uint64_t numFlatTuple);

    void appendElement(Value* value);
    void appendString(std::optional<std::string_view> value);

    // Whether elements become Python objects (an object dtype), which needs the GIL.
    bool holdsPythonObjects() const;
    // STRING and JSON: Python objects that can be copied out and created later.
    bool holdsStrings() const;

private:
    py::dtype convertToArrayType(const LogicalType& type);

public:
    py::array data;
    uint8_t* dataBuffer;
    py::array mask;
    uint8_t* maskBuffer;
    bool pythonObjects;
    LogicalType type;
    uint64_t numElements;
};

class QueryResultConverter {
public:
    explicit QueryResultConverter(lbug::main::QueryResult* queryResult);

    py::object toDF();

private:
    void fillReleasingGil();

    lbug::main::QueryResult* queryResult;
    std::vector<std::unique_ptr<NPArrayWrapper>> columns;
};
