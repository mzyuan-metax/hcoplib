DEFAULT_DIR="/opt/hpcc"
USER_HOME="$HOME"
echo "cur user home dir:$USER_HOME"

export HPCC_PATH=${1:-$DEFAULT_DIR}
export CUDA_PATH=${USER_HOME}/cu-bridge/CUDA_DIR
export CUCC_PATH=${HPCC_PATH}/tools/cu-bridge
export PATH=${CUDA_HOME}/bin:${HPCC_PATH}/htgpu_11vm/bin:${HPCC_PATH}/bin:${CUCC_PATH}/tools:${CUCC_PATH}/bin:/opt/htdriver/bin:${HPCC_PATH}/ompi/bin:${PATH}
export LD_LIBRARY_PATH=${HPCC_PATH}/lib:${HPCC_PATH}/htgpu_11vm/lib:/opt/htdriver/lib:${HPCC_PATH}/ompi/lib:${CUDA_HOME}/lib64:${CUCC_PATH}/lib/:${LD_LIBRARY_PATH}
export CUCC_CMAKE_ENTRY=2
echo "HPCC PATH: ${HPCC_PATH} Compile Code"