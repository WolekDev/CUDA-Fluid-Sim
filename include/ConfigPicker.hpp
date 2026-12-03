#pragma once

#include <string>

/* Opens a window on the current working directory. Returns the JSON file the
 * user chose, or an empty string if the window was closed. should_quit is
 * polled each frame and may be null. */
std::string pickConfigFile(bool (*should_quit)());
