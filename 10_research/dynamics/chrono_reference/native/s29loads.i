%module s29loads
%include <std_array.i>
namespace std { %template(Coefficients) array<double, 16>; }
%include <exception.i>
%exception {
    try {
        $action
    } catch (const std::exception& ex) {
        SWIG_exception(SWIG_RuntimeError, ex.what());
    }
}
%{
#include "hinge.hpp"
%}
void add_hinge_load(std::shared_ptr<chrono::ChLoadContainer>& container,
                    std::vector<std::shared_ptr<chrono::ChLoadable>>& frames,
                    const std::array<double, 16>& coefficients);
