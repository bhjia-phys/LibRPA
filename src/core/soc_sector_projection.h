#pragma once

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <mpi.h>

namespace librpa_int
{

// The symmetry projector changes the operator and the checkpoint contract.
// Unlike a performance hint, its value may never silently fall back.
inline bool soc_sector_projection_requested(MPI_Comm comm)
{
    const char* flag = std::getenv("LIBRPA_SOC_SECTOR_PROJECTION");
    const bool off = !flag || std::strcmp(flag, "0") == 0;
    const bool on = flag && std::strcmp(flag, "1") == 0;
    int enabled[2] = {int(off), int(on)};
    MPI_Allreduce(MPI_IN_PLACE, enabled, 2, MPI_INT, MPI_MIN, comm);
    if (!enabled[0] && !enabled[1])
        throw std::invalid_argument(
            "LIBRPA_SOC_SECTOR_PROJECTION must be 0 or 1 and agree on every rank");
    return enabled[1] != 0;
}

} // namespace librpa_int
