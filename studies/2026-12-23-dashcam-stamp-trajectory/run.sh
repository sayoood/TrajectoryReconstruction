# usage: run.sh CLIP   (src/CLIP.mp4, an entry in cfg.py, a folder w/)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; c=$1
python prep.py $c && python read.py $c && python motion.py $c && python speed.py $c && python fuse.py $c ${2:-vp}
