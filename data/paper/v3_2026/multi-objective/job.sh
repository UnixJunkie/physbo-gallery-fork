#!/usr/bin/zsh
#PBS -q F1cpu
#PBS -l select=1:ncpus=128:mpiprocs=8:ompthreads=16
#PBS -N bse
cd $PBS_O_WORKDIR
NPROCS=`wc -l <$PBS_NODEFILE`

UV=~/.local/bin/uv

$UV run ./vlmop2.py
$UV run ./kymn.py

for nobj in 2 3 4 5; do
  $UV run ./gaussian.py $nobj 10
done
$UV run ./plot-times.py
