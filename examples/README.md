# Examples Directory

This directory contains code snippets for the Blinky Time firmware. They are reference material, not built or tested by CI. Device configurations are not examples any more: they are JSON files in blinky_time's [`devices/registry/`](https://github.com/Jdubz/blinky_time/blob/master/devices/registry), uploaded at runtime.

## Available Examples

### Recovery Sketch
- `recovery-sketch/recovery-sketch.ino` - Minimal sketch that only blinks the built-in LED, to check that a chip runs at all.
  - **Do not upload it with `arduino-cli upload` or the Arduino IDE Upload button**; that can brick the nRF52840. For a bricked chip, follow the recovery steps in [CLAUDE.md](../CLAUDE.md) (`make uf2-upload` for a bare chip, or SWD recovery) and blinky_time's [docs/SAFETY.md](https://github.com/Jdubz/blinky_time/blob/master/docs/SAFETY.md).

## Contributing Examples

To add a new example:
1. Make sure it compiles against the current firmware headers
2. Include all necessary configuration files
3. Add a short description here
4. Test on a test device (`devices/test_devices.json`), flashed with `tools/deploy_local.py`
5. Submit a pull request
