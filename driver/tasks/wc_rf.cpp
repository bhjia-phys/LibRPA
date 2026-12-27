#include "../../src/io/global_io.h"
#include "../../src/mpi/global_mpi.h"
#include "../../src/utils/profiler.h"
#include "../driver.h"
#include "../read_data.h"
#include "../task.h"
#include "librpa_options.h"
#include "task_helper.h"

void driver::task_screened_coulomb_real_freq()
{
    using namespace librpa_int;
    using namespace librpa_int::global;

    profiler.start("wc_rf", "Standalone Wc(R/q, iw) screened Coulomb calculation");

    const bool need_vq_cut =
        !driver::get_bool(opts.use_fullcoul_eps) ||
        !driver::get_bool(opts.use_fullcoul_wc) ||
        driver_params.wc_gamma_use_cut_coulomb;

    if (need_vq_cut)
    {
        profiler.start("read_vq_cut", "Load truncated Coulomb");
        auto routing = opts.parallel_routing;
        if (routing == LIBRPA_ROUTING_AUTO)
            routing = decide_auto_routing(n_atoms, n_kpoints * opts.nfreq);

        if (routing == LIBRPA_ROUTING_RTAU)
        {
            read_Vq_full(driver_params.input_dir, driver_params.prefix_coul_cut, true,
                         driver_params.version_coul_reader,
                         driver::get_bool(opts.use_shrink_abfs));
        }
        else
        {
            read_Vq_row(driver_params.input_dir, driver_params.prefix_coul_cut, opts.vq_threshold,
                        local_atpair, true, driver_params.version_coul_reader,
                        driver::get_bool(opts.use_shrink_abfs));
        }
        profiler.stop("read_vq_cut");
    }

    driver::prepare_driver_gw_optics();

    LibrpaWcExportControls controls{};
    librpa_init_wc_export_controls(&controls);
    controls.export_rspace_mtx = driver_params.wc_export_rspace_mtx ? 1 : 0;
    controls.export_qspace_npz = driver_params.wc_export_qspace_npz ? 1 : 0;
    controls.export_qspace_ibz_only = driver_params.wc_export_qspace_ibz_only ? 1 : 0;
    controls.gamma_use_cut_coulomb = driver_params.wc_gamma_use_cut_coulomb ? 1 : 0;

    h.compute_wc_rf(opts, &controls);
    mpi_comm_global_h.barrier();
    profiler.stop("wc_rf");
}
