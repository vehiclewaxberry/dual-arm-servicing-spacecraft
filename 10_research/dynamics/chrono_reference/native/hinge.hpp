#pragma once

#include <array>
#include <Eigen/Eigenvalues>
#include <memory>
#include <stdexcept>
#include <vector>
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLoad.h"
#include "chrono/physics/ChLoadContainer.h"

namespace s29 {
using Frames = std::vector<std::shared_ptr<chrono::ChLoadable>>;
using Coefficients = std::array<double, 16>;

// Four revolute pairs per wing, ordered [inner0, outer0, ..., inner3, outer3].
// A body uses three global linear and three local angular velocity coordinates.
// Each pair shares its local Z axis. Bv is the difference of local Z rates.
class HingeLoad final : public chrono::ChLoadCustomMultiple {
  public:
    HingeLoad(Frames& frames, const Coefficients& c) : ChLoadCustomMultiple(frames), coeff(c) {}

    HingeLoad* Clone() const override {
        auto frames = loadables;
        return new HingeLoad(frames, coeff);
    }

    bool IsStiff() override { return true; }

    void ComputeQ(chrono::ChState*, chrono::ChStateDelta* speed) override {
        if (speed) {
            Apply(*speed);
        } else {
            chrono::ChStateDelta current(48, nullptr);
            LoadGetStateBlock_w(current);
            Apply(current);
        }
    }

    // R = -dQ/dv = B^T C B. K and M are zero. No numerical differentiation
    // of a load at a perturbed velocity and no lagged torques.
    void ComputeJacobian(chrono::ChState*, chrono::ChStateDelta*) override {
        m_jacobians->K.setZero();
        m_jacobians->M.setZero();
        auto& r = m_jacobians->R;
        r.setZero();
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                const double c = coeff[4 * i + j];
                r(Inner(i), Inner(j)) = r(Outer(i), Outer(j)) = c;
                r(Inner(i), Outer(j)) = r(Outer(i), Inner(j)) = -c;
            }
        }
    }

  private:
    static int Inner(int i) { return 12 * i + 5; }
    static int Outer(int i) { return 12 * i + 11; }

    void Apply(const chrono::ChStateDelta& v) {
        load_Q.setZero();
        for (int i = 0; i < 4; ++i) {
            double torque = 0;
            for (int j = 0; j < 4; ++j)
                torque += coeff[4 * i + j] * (v(Outer(j)) - v(Inner(j)));
            load_Q(Inner(i)) = torque;
            load_Q(Outer(i)) = -torque;
        }
    }

    const Coefficients coeff;
};
}  // namespace s29

inline void add_hinge_load(std::shared_ptr<chrono::ChLoadContainer>& container,
                           s29::Frames& frames,
                           const s29::Coefficients& coefficients) {
    if (!container || frames.size() != 8)
        throw std::invalid_argument("expected four hinge pairs");
    for (auto& b : frames)
        if (!std::dynamic_pointer_cast<chrono::ChBody>(b))
            throw std::invalid_argument("expected hinge bodies");
    Eigen::Matrix4d c = Eigen::Map<const Eigen::Matrix4d>(coefficients.data());
    if (!c.allFinite() || c != c.transpose())
        throw std::invalid_argument("expected a finite symmetric damping matrix");
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> eig(c, Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success || eig.eigenvalues().minCoeff() < 0.)
        throw std::invalid_argument("expected a symmetric passive damping matrix");
    container->Add(std::make_shared<s29::HingeLoad>(frames, coefficients));
}
