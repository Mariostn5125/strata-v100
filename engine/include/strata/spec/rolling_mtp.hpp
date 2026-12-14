#pragma once

#include <algorithm>
#include <array>

namespace strata::spec {

// Per-request acceptance over the last 16 MTP windows. Count candidates,
// excluding the anchor and any suffix extension.
class RollingMtp {
    struct Window { int tried = 0, accepted = 0; };
    std::array<Window, 16> recent_{};
    int count_ = 0;
    Window sum_;
public:
    void observe(int tried, int accepted) {
        if (tried < 1) return;
        auto& old = recent_[count_++ % recent_.size()];
        accepted = std::clamp(accepted, 0, tried);
        sum_.tried += tried - old.tried;
        sum_.accepted += accepted - old.accepted;
        old = {tried, accepted};
    }

    int depth(int mode) const {
        if (count_ < 4) return 2;  // start with --spec 3
        const int pct = 100 * sum_.accepted / sum_.tried;
        if (mode == 2) return 1 + (pct >= 35) + (pct >= 70) + (pct >= 83) + (pct >= 92);
        return 1 + (pct >= 46) + (pct >= 60) + (pct >= 75) + (pct >= 87);
    }
};
}  // namespace strata::spec
