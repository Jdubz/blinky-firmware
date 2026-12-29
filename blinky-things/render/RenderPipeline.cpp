#include "RenderPipeline.h"
#include "../types/BlinkyAssert.h"
#include <new>

RenderPipeline::RenderPipeline()
    : fire_(nullptr), water_(nullptr), plasmaGlobe_(nullptr), audioVis_(nullptr),
      currentGenerator_(nullptr), generatorType_(GeneratorType::FIRE),
      noOp_(nullptr), hueRotation_(nullptr),
      currentEffect_(nullptr), effectType_(EffectType::NONE),
      pixelMatrix_(nullptr), renderer_(nullptr),
      initialized_(false), width_(0), height_(0) {
}

RenderPipeline::~RenderPipeline() {
    delete renderer_;
    delete pixelMatrix_;
    delete hueRotation_;
    delete noOp_;
    delete audioVis_;
    delete plasmaGlobe_;
    delete water_;
    delete fire_;
}

bool RenderPipeline::begin(const DeviceConfig& config, ILedStrip& leds, LEDMapper& mapper) {
    width_ = config.matrix.width;
    height_ = config.matrix.height;

    // Create pixel matrix
    pixelMatrix_ = new(std::nothrow) PixelMatrix(width_, height_);
    if (!pixelMatrix_ || !pixelMatrix_->isValid()) {
        return false;
    }

    // Create all generators
    fire_ = new(std::nothrow) Fire();
    if (!fire_ || !fire_->begin(config)) {
        return false;
    }

    water_ = new(std::nothrow) Water();
    if (!water_ || !water_->begin(config)) {
        return false;
    }

    plasmaGlobe_ = new(std::nothrow) PlasmaGlobe();
    if (!plasmaGlobe_ || !plasmaGlobe_->begin(config)) {
        return false;
    }

    audioVis_ = new(std::nothrow) Audio();
    if (!audioVis_ || !audioVis_->begin(config)) {
        return false;
    }

    // Create all effects
    noOp_ = new(std::nothrow) NoOpEffect();
    if (!noOp_) {
        return false;
    }
    noOp_->begin(width_, height_);

    hueRotation_ = new(std::nothrow) HueRotationEffect(0.0f, 0.0f);
    if (!hueRotation_) {
        return false;
    }
    hueRotation_->begin(width_, height_);

    // Create renderer
    renderer_ = new(std::nothrow) EffectRenderer(leds, mapper);
    if (!renderer_) {
        return false;
    }
    ledBrightness_.begin(&leds);

    // Set defaults: Fire generator, no effect
    currentGenerator_ = fire_;
    generatorType_ = GeneratorType::FIRE;
    currentEffect_ = noOp_;
    effectType_ = EffectType::NONE;

    // Allocate frame-metrics buffers sized to the final matrix.
    metrics_.reset(width_ * height_);

    initialized_ = true;
    return true;
}

void RenderPipeline::render(const AudioControl& audio) {
    if (!initialized_) return;

    // initialized_ guarantees all pointers are valid (set in begin())
    pixelMatrix_->clear();
    if (testPattern_.active()) {
        testPattern_.fill(*pixelMatrix_);
        generatorPaused_ = true;
    } else {
        // Back from a test pattern: the generator didn't run meanwhile, so its clocks restart
        // rather than catch up the paused span in one long render (a late frame).
        if (generatorPaused_) {
            currentGenerator_->restartClocks();
            generatorPaused_ = false;
        }
        currentGenerator_->generate(*pixelMatrix_, audio);
        if (effectType_ != EffectType::NONE) {
            currentEffect_->apply(pixelMatrix_);
        }
    }
    // Compute visual metrics on the post-effect matrix — what the
    // generator + effect chain is producing. Done before renderer_ so
    // the measurement is independent of LED-mapper layout decisions.
    metrics_.processFrame(*pixelMatrix_);
    renderer_->render(*pixelMatrix_);
}

bool RenderPipeline::setGenerator(GeneratorType type) {
    if (!initialized_) return false;

    Generator* newGen = nullptr;
    switch (type) {
        case GeneratorType::FIRE:
            newGen = fire_;
            break;
        case GeneratorType::WATER:
            newGen = water_;
            break;
        case GeneratorType::LIGHTNING:
            newGen = plasmaGlobe_;
            break;
        case GeneratorType::AUDIO:
            newGen = audioVis_;
            break;
    }
    BLINKY_ASSERT(newGen, "RenderPipeline::setGenerator: unknown type (refused)");
    if (!newGen) return false;

    // All generator pointers are guaranteed valid after begin()
    newGen->reset();
    currentGenerator_ = newGen;
    generatorType_ = type;
    return true;
}

GeneratorType RenderPipeline::getGeneratorType() const {
    return generatorType_;
}

const char* RenderPipeline::getGeneratorName() const {
    return currentGenerator_->getName();
}

bool RenderPipeline::setEffect(EffectType type) {
    if (!initialized_) return false;

    switch (type) {
        case EffectType::NONE:
            currentEffect_ = noOp_;
            effectType_ = EffectType::NONE;
            return true;

        case EffectType::HUE_ROTATION:
            currentEffect_ = hueRotation_;
            effectType_ = EffectType::HUE_ROTATION;
            return true;
    }
    BLINKY_ASSERT(false, "RenderPipeline::setEffect: unknown type (refused)");
    return false;
}

EffectType RenderPipeline::getEffectType() const {
    return effectType_;
}

const char* RenderPipeline::getEffectName() const {
    switch (effectType_) {
        case EffectType::NONE:
            return "None";
        case EffectType::HUE_ROTATION:
            return "HueRotation";
    }
    BLINKY_ASSERT(false, "RenderPipeline: unknown effect type");
    return "invalid";
}

// Parameter access - returns mutable pointers to generator params
FireParams* RenderPipeline::getFireParams() {
    return fire_ ? &fire_->getParamsMutable() : nullptr;
}

WaterParams* RenderPipeline::getWaterParams() {
    return water_ ? &water_->getParamsMutable() : nullptr;
}

PlasmaGlobeParams* RenderPipeline::getPlasmaGlobeParams() {
    return plasmaGlobe_ ? &plasmaGlobe_->getParamsMutable() : nullptr;
}

AudioParams* RenderPipeline::getAudioVisParams() {
    return audioVis_ ? &audioVis_->getParamsMutable() : nullptr;
}

// apply*Params() removed — get*Params() returns mutable pointers,
// so parameter modifications take effect immediately with no sync step.

// Static helpers for listing options
// Indexed by callers that loop to NUM_GENERATORS / NUM_EFFECTS.
namespace {
struct GeneratorEntry { const char* name; GeneratorType type; };
struct EffectEntry { const char* name; EffectType type; };
const GeneratorEntry GENERATORS[] = {
    {"fire", GeneratorType::FIRE},
    {"water", GeneratorType::WATER},
    {"plasma", GeneratorType::LIGHTNING},
    {"audio", GeneratorType::AUDIO},
};
const EffectEntry EFFECTS[] = {
    {"none", EffectType::NONE},
    {"hue", EffectType::HUE_ROTATION},
};
static_assert(sizeof(GENERATORS) / sizeof(GENERATORS[0]) == RenderPipeline::NUM_GENERATORS, "one entry per generator");
static_assert(sizeof(EFFECTS) / sizeof(EFFECTS[0]) == RenderPipeline::NUM_EFFECTS, "one entry per effect");
}  // namespace

const char* RenderPipeline::getGeneratorNameByIndex(int index) { return GENERATORS[index].name; }
const char* RenderPipeline::getEffectNameByIndex(int index) { return EFFECTS[index].name; }
GeneratorType RenderPipeline::getGeneratorTypeByIndex(int index) { return GENERATORS[index].type; }
EffectType RenderPipeline::getEffectTypeByIndex(int index) { return EFFECTS[index].type; }
