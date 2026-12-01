#pragma once

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace erp {
namespace fs = std::filesystem;

inline std::string jsonString(const std::string& s) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 32)
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
                else out << c;
        }
    }
    out << '"';
    return out.str();
}

inline void saveText(const fs::path& path, const std::string& s) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path);
    out << s;
    out.close();
}

inline bool fault(const std::string& name) {
    const char* env = std::getenv("ERP_FAULT");
    if (!env) return false;
    std::istringstream list(env);
    std::string faultName;
    while (std::getline(list, faultName, ',')) if (faultName == name) return true;
    return false;
}
} // namespace erp
