#pragma once

#include <string>
#include "librpa_handler.h"

namespace driver
{
//! Root-only preflight before any native output can invalidate an existing package.
void check_crpa_dmft_destination(const std::string& directory);

//! Root-only singleton scalar export; query zero in continued must be z=0.
//! The caller keeps both handles alive and propagates exceptions collectively.
void write_crpa_dmft(const LibrpaCrpaResult* result,
                     const LibrpaCrpaContinuedResult* continued,
                     const std::string& directory);
}  // namespace driver
