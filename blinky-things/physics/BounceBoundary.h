#pragma once

#include "BoundaryBehavior.h"

/**
 * BounceBoundary - Bounce particles off edges
 *
 * Used for lightning effects where bolts should stay visible
 * longer by bouncing off walls. Velocity is reversed and
 * damped (80% retention) to prevent infinite bouncing.
 */
class BounceBoundary : public BoundaryBehavior {
public:
    explicit BounceBoundary(float damping = 0.8f) : damping_(damping) {}

    BoundaryAction checkBounds(const Particle* p,
                               uint16_t width, uint16_t height) const override {
        if (p->x < 0 || p->x >= width || p->y < 0 || p->y >= height) {
            return BoundaryAction::BOUNCE;
        }
        return BoundaryAction::NONE;
    }

    void applyCorrection(Particle* p, uint16_t width, uint16_t height) override {
        // The overshoot past an edge is reflected back inside (clamping lost it, so where a bounce
        // landed depended on the frame's dt), then held inside the matrix.
        if (p->x < 0 || p->x >= width) {
            p->x = reflect(p->x, width);
            p->vx = -p->vx * damping_;
        }
        if (p->y < 0 || p->y >= height) {
            p->y = reflect(p->y, height);
            p->vy = -p->vy * damping_;
        }
    }

private:
    // pos reflected off the edge it crossed, kept in [0, size): a far overshoot (more than the
    // matrix) stops at the edge. Tiny offset at the far edge prevents re-triggering next frame.
    static float reflect(float pos, uint16_t size) {
        const float hi = size - 0.001f;
        if (pos < 0) pos = -pos;
        else pos = 2.0f * size - pos;
        if (pos < 0) pos = 0;
        if (pos > hi) pos = hi;
        return pos;
    }

    float damping_;
};
