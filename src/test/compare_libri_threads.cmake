# Compare the same sparse tensor contraction in independent single-rank processes.
cmake_minimum_required(VERSION 3.16)
if(NOT DEFINED PROBE OR NOT EXISTS "${PROBE}" OR NOT DEFINED OUTDIR)
  message(FATAL_ERROR "Supply -DPROBE=<built probe> and -DOUTDIR=<output directory>")
endif()
file(MAKE_DIRECTORY "${OUTDIR}")
foreach(trial 1-a 4-a 4-b)
  string(SUBSTRING "${trial}" 0 1 threads)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "OMP_NUM_THREADS=${threads}" OMP_DYNAMIC=FALSE
            MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 I_MPI_PIN=0 "${PROBE}"
            "${OUTDIR}/${trial}-real.bin" "${OUTDIR}/${trial}-complex.bin"
    RESULT_VARIABLE result TIMEOUT 60)
  if(NOT result STREQUAL "0")
    message(FATAL_ERROR "LibRI contraction probe ${trial} failed: ${result}")
  endif()
endforeach()
foreach(type real complex)
  file(SHA256 "${OUTDIR}/1-a-${type}.bin" serial)
  foreach(trial 4-a 4-b)
    file(SHA256 "${OUTDIR}/${trial}-${type}.bin" parallel)
    if(NOT serial STREQUAL parallel)
      message(FATAL_ERROR "${type} ${trial} SHA-256 ${parallel}, serial ${serial}")
    endif()
  endforeach()
  message(STATUS "${type}: ${serial}")
endforeach()
