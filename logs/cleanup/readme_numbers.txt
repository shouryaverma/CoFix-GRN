== main (method R set metric value lo hi)
v2 0 4p5 count 0.780 0.744 0.816
v2 0 5p5 count 0.740 0.700 0.778
v2 0 6p6 count 0.708 0.668 0.748
v2 0 pool_train count 0.842 0.824 0.860
v2 0 pool_unseen count 0.773 0.760 0.786
v2 0 4p5 fp_hd 0.649 0.606 0.695
v2 0 5p5 fp_hd 0.627 0.585 0.672
v2 0 6p6 fp_hd 0.479 0.436 0.526
v2 0 pool_train fp_hd 0.835 0.814 0.855
v2 0 pool_unseen fp_hd 0.654 0.637 0.671
v2 0 4p5 fp_prec 0.675 0.629 0.722
v2 0 5p5 fp_prec 0.625 0.577 0.673
v2 0 6p6 fp_prec 0.542 0.499 0.589
v2 0 pool_train fp_prec 0.853 0.832 0.873
v2 0 pool_unseen fp_prec 0.694 0.678 0.710
v2 0 4p5 stable_acc 0.755 0.724 0.784
v2 0 5p5 stable_acc 0.728 0.697 0.759
v2 0 6p6 stable_acc 0.629 0.595 0.664
v2 0 pool_train stable_acc 0.867 0.854 0.880
v2 0 pool_unseen stable_acc 0.762 0.752 0.773
v2 15 4p5 count 0.784 0.748 0.820
v2 15 5p5 count 0.736 0.696 0.774
v2 15 6p6 count 0.696 0.656 0.736
v2 15 pool_train count 0.849 0.831 0.867
v2 15 pool_unseen count 0.772 0.759 0.785
v2 15 4p5 fp_hd 0.763 0.725 0.801
v2 15 5p5 fp_hd 0.713 0.676 0.750
v2 15 6p6 fp_hd 0.593 0.552 0.638
v2 15 pool_train fp_hd 0.859 0.840 0.877
v2 15 pool_unseen fp_hd 0.731 0.716 0.746
v2 15 4p5 fp_prec 0.789 0.751 0.825
v2 15 5p5 fp_prec 0.708 0.663 0.755
v2 15 6p6 fp_prec 0.667 0.623 0.711
v2 15 pool_train fp_prec 0.879 0.860 0.897
v2 15 pool_unseen fp_prec 0.773 0.759 0.787
v2 15 4p5 stable_acc 0.790 0.762 0.817
v2 15 5p5 stable_acc 0.759 0.731 0.789
v2 15 6p6 stable_acc 0.691 0.660 0.723
v2 15 pool_train stable_acc 0.870 0.857 0.883
v2 15 pool_unseen stable_acc 0.790 0.780 0.799
whole 0 4p5 count 0.060 0.040 0.082
whole 0 5p5 count 0.016 0.006 0.028
whole 0 6p6 count 0.004 0.000 0.010
whole 0 pool_train count 0.787 0.766 0.807
whole 0 pool_unseen count 0.403 0.391 0.415
whole 0 4p5 fp_hd 0.439 0.393 0.488
whole 0 5p5 fp_hd 0.400 0.360 0.445
whole 0 6p6 fp_hd 0.296 0.262 0.334
whole 0 pool_train fp_hd 0.614 0.589 0.640
whole 0 pool_unseen fp_hd 0.425 0.409 0.441
whole 0 4p5 fp_prec 0.103 0.097 0.110
whole 0 5p5 fp_prec 0.075 0.070 0.081
whole 0 6p6 fp_prec 0.051 0.047 0.056
whole 0 pool_train fp_prec 0.672 0.646 0.699
whole 0 pool_unseen fp_prec 0.148 0.144 0.151
whole 0 4p5 stable_acc 0.101 0.089 0.115
whole 0 5p5 stable_acc 0.060 0.055 0.065
whole 0 6p6 stable_acc 0.042 0.038 0.045
whole 0 pool_train stable_acc 0.731 0.713 0.749
whole 0 pool_unseen stable_acc 0.376 0.366 0.387
majority 0 4p5 count 0.456 0.412 0.498
majority 0 5p5 count 0.458 0.412 0.502
majority 0 6p6 count 0.400 0.358 0.444
majority 0 pool_train count 0.538 0.513 0.563
majority 0 pool_unseen count 0.476 0.461 0.492
majority 15 4p5 count 0.456 0.412 0.498
majority 15 5p5 count 0.458 0.412 0.502
majority 15 6p6 count 0.400 0.358 0.444
majority 15 pool_train count 0.538 0.513 0.563
majority 15 pool_unseen count 0.476 0.461 0.492
== seeds R=0 (set metric seed0 seed1 seed2 mean sd v2)
pool_train count 0.838 0.837 0.831 0.835 0.004 0.842
pool_train fp_hd 0.827 0.826 0.825 0.826 0.001 0.835
pool_train fp_prec 0.843 0.837 0.846 0.842 0.004 0.853
pool_train stable_acc 0.859 0.860 0.859 0.860 0.001 0.867
pool_unseen count 0.757 0.769 0.765 0.764 0.006 0.773
pool_unseen fp_hd 0.641 0.649 0.642 0.644 0.004 0.654
pool_unseen fp_prec 0.676 0.676 0.685 0.679 0.005 0.694
pool_unseen stable_acc 0.747 0.751 0.751 0.750 0.002 0.762
== paired (comparison R set metric diff lo hi)
v2-whole 0 pool_train count 0.055 0.037 0.074
v2-whole 0 pool_unseen count 0.370 0.355 0.385
v2-whole 0 pool_train fp_hd 0.221 0.199 0.242
v2-whole 0 pool_unseen fp_hd 0.229 0.216 0.242
v2-whole 0 pool_train fp_prec 0.180 0.154 0.206
v2-whole 0 pool_unseen fp_prec 0.546 0.531 0.562
v2-whole 0 pool_train stable_acc 0.136 0.120 0.152
v2-whole 0 pool_unseen stable_acc 0.386 0.375 0.397
v2-whole 15 pool_train count 0.063 0.044 0.081
v2-whole 15 pool_unseen count 0.369 0.354 0.384
v2-whole 15 pool_train fp_hd 0.128 0.111 0.145
v2-whole 15 pool_unseen fp_hd 0.112 0.099 0.126
v2-whole 15 pool_train fp_prec 0.079 0.057 0.100
v2-whole 15 pool_unseen fp_prec 0.557 0.543 0.572
v2-whole 15 pool_train stable_acc 0.087 0.073 0.100
v2-whole 15 pool_unseen stable_acc 0.348 0.338 0.359
v2-members 0 pool_train count 0.007 -0.001 0.014
v2-members 0 pool_unseen count 0.009 0.004 0.015
v2-members 0 pool_train fp_hd 0.009 -0.001 0.018
v2-members 0 pool_unseen fp_hd 0.010 0.005 0.015
v2-members 0 pool_train fp_prec 0.011 0.002 0.019
v2-members 0 pool_unseen fp_prec 0.015 0.009 0.021
v2-members 0 pool_train stable_acc 0.008 0.003 0.013
v2-members 0 pool_unseen stable_acc 0.012 0.008 0.016
v2-members 15 pool_train count 0.007 -0.000 0.015
v2-members 15 pool_unseen count 0.005 -0.001 0.011
v2-members 15 pool_train fp_hd 0.003 -0.005 0.011
v2-members 15 pool_unseen fp_hd 0.005 -0.000 0.011
v2-members 15 pool_train fp_prec 0.007 -0.002 0.016
v2-members 15 pool_unseen fp_prec 0.010 0.004 0.017
v2-members 15 pool_train stable_acc 0.005 -0.001 0.011
v2-members 15 pool_unseen stable_acc 0.006 0.002 0.010
== dag (method R set metric value lo hi)
v2 0 dag_chain333 count 0.770 0.732 0.806
v2 0 dag_chain444 count 0.652 0.610 0.694
v2 0 dag_chain3333 count 0.728 0.688 0.766
v2 0 dag_fanout333 count 0.830 0.796 0.862
v2 0 dag_fanin333 count 0.770 0.732 0.806
v2 0 dag_diamond3333 count 0.704 0.662 0.744
v2 0 dag_all count 0.742 0.726 0.757
v2 0 dag_chain333 fp_hd 0.815 0.780 0.851
v2 0 dag_chain444 fp_hd 0.557 0.510 0.608
v2 0 dag_chain3333 fp_hd 0.770 0.725 0.815
v2 0 dag_fanout333 fp_hd 0.819 0.776 0.864
v2 0 dag_fanin333 fp_hd 0.777 0.719 0.834
v2 0 dag_diamond3333 fp_hd 0.661 0.561 0.748
v2 0 dag_all fp_hd 0.720 0.689 0.746
v2 0 dag_chain333 fp_prec 0.802 0.764 0.840
v2 0 dag_chain444 fp_prec 0.612 0.558 0.666
v2 0 dag_chain3333 fp_prec 0.767 0.731 0.801
v2 0 dag_fanout333 fp_prec 0.803 0.753 0.852
v2 0 dag_fanin333 fp_prec 0.819 0.776 0.859
v2 0 dag_diamond3333 fp_prec 0.645 0.495 0.771
v2 0 dag_all fp_prec 0.730 0.682 0.766
v2 0 dag_chain333 stable_acc 0.839 0.814 0.863
v2 0 dag_chain444 stable_acc 0.682 0.650 0.713
v2 0 dag_chain3333 stable_acc 0.788 0.761 0.814
v2 0 dag_fanout333 stable_acc 0.862 0.838 0.884
v2 0 dag_fanin333 stable_acc 0.834 0.809 0.858
v2 0 dag_diamond3333 stable_acc 0.779 0.751 0.806
v2 0 dag_all stable_acc 0.797 0.786 0.808
v2 15 dag_chain333 count 0.778 0.740 0.814
v2 15 dag_chain444 count 0.658 0.616 0.700
v2 15 dag_chain3333 count 0.732 0.692 0.770
v2 15 dag_fanout333 count 0.836 0.804 0.868
v2 15 dag_fanin333 count 0.780 0.742 0.816
v2 15 dag_diamond3333 count 0.718 0.678 0.756
v2 15 dag_all count 0.750 0.734 0.765
v2 15 dag_chain333 fp_hd 0.849 0.816 0.881
v2 15 dag_chain444 fp_hd 0.628 0.585 0.672
v2 15 dag_chain3333 fp_hd 0.825 0.787 0.862
v2 15 dag_fanout333 fp_hd 0.854 0.815 0.892
v2 15 dag_fanin333 fp_hd 0.803 0.757 0.849
v2 15 dag_diamond3333 fp_hd 0.728 0.630 0.811
v2 15 dag_all fp_hd 0.770 0.742 0.794
v2 15 dag_chain333 fp_prec 0.836 0.800 0.872
v2 15 dag_chain444 fp_prec 0.681 0.636 0.726
v2 15 dag_chain3333 fp_prec 0.818 0.786 0.849
v2 15 dag_fanout333 fp_prec 0.856 0.814 0.895
v2 15 dag_fanin333 fp_prec 0.824 0.783 0.864
v2 15 dag_diamond3333 fp_prec 0.755 0.642 0.841
v2 15 dag_all fp_prec 0.788 0.757 0.813
v2 15 dag_chain333 stable_acc 0.848 0.824 0.871
v2 15 dag_chain444 stable_acc 0.702 0.671 0.731
v2 15 dag_chain3333 stable_acc 0.810 0.785 0.833
v2 15 dag_fanout333 stable_acc 0.875 0.853 0.896
v2 15 dag_fanin333 stable_acc 0.840 0.816 0.864
v2 15 dag_diamond3333 stable_acc 0.803 0.776 0.828
v2 15 dag_all stable_acc 0.813 0.802 0.823
majority 0 dag_chain333 count 0.406 0.362 0.448
majority 0 dag_chain444 count 0.364 0.322 0.406
majority 0 dag_chain3333 count 0.336 0.294 0.378
majority 0 dag_fanout333 count 0.458 0.416 0.502
majority 0 dag_fanin333 count 0.410 0.366 0.452
majority 0 dag_diamond3333 count 0.390 0.346 0.434
majority 0 dag_all count 0.394 0.377 0.412
majority 15 dag_chain333 count 0.406 0.362 0.448
majority 15 dag_chain444 count 0.364 0.322 0.406
majority 15 dag_chain3333 count 0.336 0.294 0.378
majority 15 dag_fanout333 count 0.458 0.416 0.502
majority 15 dag_fanin333 count 0.410 0.366 0.452
majority 15 dag_diamond3333 count 0.390 0.346 0.434
majority 15 dag_all count 0.394 0.377 0.412
== bootstrap ensemble vs seed0
final ensemble  reference seed0  subset all  bootstrap 10000, 95% percentile intervals

R=0  final run
set          cases    maj count                   count-maj               fp_hd                   fp_hd-rand              stab_acc                stab_cnt               
test_3p3       500  0.526  0.864 [ 0.834, 0.894]   0.338 [ 0.292, 0.384]   0.865 [ 0.830, 0.898]   0.865 [ 0.830, 0.898]   0.893 [ 0.872, 0.913]   0.872 [ 0.842, 0.900] 
test_2p4       500  0.534  0.824 [ 0.790, 0.856]   0.290 [ 0.244, 0.334]   0.817 [ 0.784, 0.850]   0.815 [ 0.782, 0.848]   0.849 [ 0.824, 0.873]   0.842 [ 0.810, 0.874] 
test_4p2       500  0.554  0.838 [ 0.806, 0.870]   0.284 [ 0.238, 0.330]   0.824 [ 0.784, 0.862]   0.824 [ 0.784, 0.862]   0.860 [ 0.835, 0.883]   0.846 [ 0.814, 0.876] 
test_3p4       500  0.502  0.812 [ 0.778, 0.844]   0.310 [ 0.266, 0.354]   0.748 [ 0.696, 0.798]   0.748 [ 0.696, 0.798]   0.826 [ 0.799, 0.852]   0.816 [ 0.780, 0.850] 
test_4p3       500  0.506  0.776 [ 0.740, 0.812]   0.270 [ 0.226, 0.314]   0.719 [ 0.677, 0.762]   0.719 [ 0.677, 0.762]   0.799 [ 0.771, 0.827]   0.794 [ 0.758, 0.828] 
test_4p4       500  0.532  0.786 [ 0.750, 0.822]   0.254 [ 0.208, 0.300]   0.658 [ 0.608, 0.710]   0.658 [ 0.608, 0.710]   0.772 [ 0.743, 0.801]   0.800 [ 0.766, 0.836] 
test_3p5       500  0.488  0.772 [ 0.734, 0.808]   0.284 [ 0.240, 0.328]   0.670 [ 0.620, 0.721]   0.670 [ 0.620, 0.721]   0.787 [ 0.759, 0.815]   0.796 [ 0.760, 0.830] 
test_5p3       500  0.470  0.812 [ 0.776, 0.846]   0.342 [ 0.296, 0.388]   0.729 [ 0.679, 0.780]   0.729 [ 0.679, 0.780]   0.801 [ 0.773, 0.829]   0.828 [ 0.794, 0.860] 
test_4p5       500  0.456  0.780 [ 0.744, 0.816]   0.324 [ 0.278, 0.370]   0.649 [ 0.605, 0.694]   0.649 [ 0.605, 0.694]   0.755 [ 0.725, 0.783]   0.778 [ 0.742, 0.814] 
test_5p5       500  0.458  0.740 [ 0.702, 0.778]   0.282 [ 0.238, 0.328]   0.627 [ 0.585, 0.672]   0.627 [ 0.585, 0.672]   0.728 [ 0.697, 0.759]   0.754 [ 0.716, 0.790] 
test_6p6       500  0.400  0.708 [ 0.668, 0.748]   0.308 [ 0.260, 0.354]   0.479 [ 0.436, 0.525]   0.479 [ 0.436, 0.525]   0.629 [ 0.594, 0.663]   0.744 [ 0.704, 0.782] 
pool_train    1500  0.538  0.842 [ 0.823, 0.861]   0.304 [ 0.277, 0.331]   0.835 [ 0.815, 0.855]   0.834 [ 0.814, 0.855]   0.867 [ 0.854, 0.881]   0.853 [ 0.835, 0.871] 
pool_unseen   4000  0.476  0.773 [ 0.760, 0.786]   0.297 [ 0.281, 0.313]   0.654 [ 0.637, 0.671]   0.654 [ 0.637, 0.671]   0.762 [ 0.751, 0.773]   0.789 [ 0.776, 0.801] 

R=0  ensemble minus seed0
set          cases d count                 d fp_hd                 d stab_acc             
test_3p3       500  0.000 [-0.020, 0.022]  -0.006 [-0.034, 0.023]   0.004 [-0.010, 0.018] 
test_2p4       500  0.012 [-0.008, 0.032]   0.016 [-0.007, 0.039]   0.013 [-0.002, 0.028] 
test_4p2       500  0.000 [-0.020, 0.020]   0.014 [-0.003, 0.032]   0.007 [-0.007, 0.021] 
test_3p4       500  0.028 [ 0.006, 0.050]   0.013 [-0.013, 0.038]   0.021 [ 0.005, 0.036] 
test_4p3       500 -0.008 [-0.028, 0.012]   0.010 [-0.009, 0.028]   0.003 [-0.011, 0.018] 
test_4p4       500  0.018 [-0.004, 0.042]   0.030 [ 0.008, 0.053]   0.023 [ 0.008, 0.039] 
test_3p5       500  0.014 [-0.008, 0.036]   0.028 [ 0.008, 0.049]   0.019 [ 0.001, 0.036] 
test_5p3       500  0.006 [-0.016, 0.028]   0.010 [-0.006, 0.026]   0.007 [-0.007, 0.022] 
test_4p5       500  0.024 [ 0.000, 0.048]   0.013 [-0.006, 0.034]   0.020 [ 0.001, 0.039] 
test_5p5       500  0.010 [-0.014, 0.034]   0.002 [-0.019, 0.024]   0.019 [ 0.002, 0.036] 
test_6p6       500  0.034 [ 0.004, 0.066]  -0.004 [-0.022, 0.015]   0.009 [-0.011, 0.029] 
pool_train    1500  0.004 [-0.008, 0.016]   0.008 [-0.006, 0.022]   0.008 [-0.000, 0.017] 
pool_unseen   4000  0.016 [ 0.007, 0.024]   0.012 [ 0.005, 0.020]   0.015 [ 0.009, 0.021] 

R=15  final run
set          cases    maj count                   count-maj               fp_hd                   fp_hd-rand              stab_acc                stab_cnt               
test_3p3       500  0.526  0.870 [ 0.840, 0.898]   0.344 [ 0.298, 0.390]   0.879 [ 0.846, 0.909]   0.480 [ 0.445, 0.514]   0.886 [ 0.865, 0.907]   0.856 [ 0.826, 0.886] 
test_2p4       500  0.534  0.832 [ 0.798, 0.864]   0.298 [ 0.252, 0.344]   0.838 [ 0.806, 0.869]   0.431 [ 0.401, 0.461]   0.853 [ 0.828, 0.877]   0.828 [ 0.794, 0.860] 
test_4p2       500  0.554  0.846 [ 0.814, 0.876]   0.292 [ 0.246, 0.340]   0.861 [ 0.828, 0.893]   0.472 [ 0.441, 0.503]   0.871 [ 0.847, 0.893]   0.836 [ 0.802, 0.868] 
test_3p4       500  0.502  0.806 [ 0.770, 0.840]   0.304 [ 0.260, 0.350]   0.800 [ 0.761, 0.839]   0.458 [ 0.426, 0.490]   0.833 [ 0.807, 0.857]   0.792 [ 0.756, 0.826] 
== sha256
4ba5a27c0e4c171ed67d2bb86581683b91bc86292ad9a26fffab8f64d6d17b65  release/forced_seed0.pt
1cc855b2c9a911285387ed60dbc2ba7a09400753b476407d5a81ff13121b17f7  release/forced_seed1.pt
9fbf73d8c0783b42b9211acc91a540ad82b31826063b2f30c0d886c7732f2e4f  release/forced_seed2.pt
f0a96929dfdb8d3e5464762b02506a2721d0c245ac6b299b74224f80e82b2a51  release/root_seed0.pt
f8c261c9a93b9da97f5579a71d9cea6f46436fb2c09774fd4640524b79e9198b  release/root_seed1.pt
92991c5311553b2507d6cdd18de0b0ec5556961a5399ff0c117ef99b637814ac  release/root_seed2.pt
7640f689a2339d7083cd5f6957c187c8b2aff13f13e0475b81d54de222630526  release/whole.pt
== job usage
-- jobs/data.sh
# Every dataset from scratch. Rerunning skips finished parts (.done markers, finished shards).
#
#   nohup bash jobs/data.sh > logs/data/data.out 2>&1 &
#
# 1. Corpus A on the GPU (generate.py root, preset corpus_a), then its cache.
# 2. CPU tasks, JOBS at a time, one thread each: Corpus D (6 jobs), the composition test and
#    calibration sets of SCC pairs and of DAGs, the gap gene networks, Corpus W (500 train, 5 val
#    and 2 test shards of 2000 cases).
# 3. Corpus D and Corpus W caches.
# Data in work/full/, logs in logs/data/.

-- jobs/evaluate.sh
# Evaluation on the composition test and calibration sets at R = 0 and 15 Newton steps per SCC, then
# the selective count and the bootstrap intervals; needs jobs/data.sh.
#
#   nohup bash jobs/evaluate.sh > logs/eval/evaluate.out 2>&1 &
#   RELEASE=work/release nohup bash jobs/evaluate.sh > logs/eval/evaluate.out 2>&1 &   # after jobs/train.sh
#
# Runs, in parallel on the GPU: seed0, seed1, seed2 (one model each) and ensemble (all three) on the
# SCC-pair and DAG sets and the gap gene networks; whole (whole-network baseline) on the SCC-pair test
# sets. Checkpoints from RELEASE (default release/). Outputs logs/eval/<run>/<set>_r<R>.{csv,json,log}
# and gap_gene_r<R>.json; finished files are skipped.

-- jobs/homotopy.sh
# Homotopy-continuation baseline (HomotopyContinuation.jl, polyhedral homotopy, conservative tracking,
# one thread per process) on the timing sets of analysis.py timing.
#
#   nohup bash jobs/homotopy.sh mv    > logs/homotopy/mv.out 2>&1 &      # mixed volumes only
#   nohup bash jobs/homotopy.sh solve > logs/homotopy/solve.out 2>&1 &
#
# SPECS: set:path cap:shards. A case with more paths than the cap is recorded unsolved and its time is
# projected by evaluate.py homotopy. The cases of a set are split over its shards (one process each,
# every case on one thread). solve resumes (existing case files are skipped), then scores every set
# with evaluate.py homotopy into logs/homotopy/summary.{csv,txt}.
# Julia, its depot and its temporary files live under tools/.
-- jobs/timing.sh
# The timed runs, one after the other, on an otherwise idle machine: the homotopy-continuation solve
# (jobs/homotopy.sh solve), then analysis.py timing with seed 0, the ensemble, the whole-network
# baseline and the solver budgets on cuda and cpu. Checkpoints from RELEASE (default release/).
#
#   nohup bash jobs/timing.sh > logs/timing/timing.out 2>&1 &
#
# Both steps resume when rerun.

set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
-- jobs/train.sh
# Training on the GPU; needs jobs/data.sh.
#
#   nohup bash jobs/train.sh 0     > logs/train/seed0.out 2>&1 &   # root and forced networks, seed 0 (also 1, 2)
#   nohup bash jobs/train.sh whole > logs/train/whole.out 2>&1 &   # whole-network baseline
#
# Checkpoints in work/train/<name>/ (training resumes from last.pt), logs in logs/train/. best.pt is
# copied to RELEASE (default work/release/) as root_seed<S>.pt, forced_seed<S>.pt or whole.pt, the
# names jobs/evaluate.sh and jobs/timing.sh read; release/ is never written.
# Budgets: root 60 x 2000 x 256, forced 60 x 2000 x 128. whole: 90 x 2000 x 256 (the two together),
# Corpus A and Corpus W in equal shares of every batch, 32 slots (composed networks reach 18 fixed points).

== module usage
-- compositions.py
"""Composed GRNs with every fixed point: evaluation datasets, the whole-network corpus and the
Drosophila gap gene networks.

    python compositions.py pair --corpus_cache work/full/corpusA/cache --out_dir work/full/compositions/test_4p5 \
        --split test --na 4 --nb 5 --n_cases 500 --n_cross 2 --seed 3101
    python compositions.py dag --corpus_cache work/full/corpusA/cache \
        --out_dir work/full/compositions/test_dag_diamond3333 --split test --sizes 3 3 3 3 \
        --edges 0-1 0-2 1-3 2-3 --n_cases 500 --n_cross 2 --seed 5106 --no_cuda
    python compositions.py whole_corpus --corpus_cache work/full/corpusA/cache --out_dir work/full/corpusW \
        --split train --shard 0 --n_cases 2000 --seed 70000 --no_cuda
    python compositions.py gap_gene --out_base work/full/real_grn

pair: SCC_A (na genes, root) -> SCC_B (nb genes, forced). Both SCCs are parameterised Corpus A
samples of one topology split (test: topologies the root network never trained on); n_cross distinct
A -> B edges with the Corpus A switch-phase prior (threshold within 10^0.8 of the geometric middle of
the source gene's expression range, fold-change 10..100 or 0.01..0.2, phase-1 Hill weights); the full
system solved with solver.LABEL_CONFIG, n_cert recording the Brouwer certificate; source holds the
Corpus A sample indices.
dag: one Corpus A sample per entry of --sizes, n_cross edges along every DAG edge i-j (i < j); the
threshold of an edge is centred on the source gene's range including the cross edges drawn into it
before (edges in order of source SCC). The condensation of every case is exactly the given DAG.
whole_corpus: training data of the whole-network baseline in the Corpus A shard layout: shapes 3+3,
2+4, 4+2 in proportions 4:1:1, solved in batches and checked with solver.verify_batch.
gap_gene: Model A (Reinitz / Manu 2009, one 4-gene SCC {Hb, Kr, Gt, Kni} with the weak Kr -| Hb) and
Model B (Papatsenko / Levine 2011, toggles {Hb, Kni} -> {Kr, Gt}, no Kr -| Hb), one case per AP
-- analysis.py
"""Bootstrap intervals, risk-controlled deferral of the count, and wall-clock time against the solver.

    python analysis.py bootstrap --log_root logs/eval --final ensemble --reference seed0 \
        --out logs/eval/bootstrap_ensemble_seed0.txt
    python analysis.py select --log_root logs/eval --runs seed0 seed1 seed2 ensemble --alphas 0.05 0.1 \
        --delta 0.1 --out logs/eval/select
    python analysis.py timing --root release/root_seed0.pt --forced release/forced_seed0.pt \
        --ensemble_root release/root_seed0.pt release/root_seed1.pt release/root_seed2.pt \
        --ensemble_forced release/forced_seed0.pt release/forced_seed1.pt release/forced_seed2.pt \
        --whole_ckpt release/whole.pt --data_root work/full/compositions \
        --sets test_3p3 test_4p4 test_5p5 test_6p6 --max_cases 100 --devices cuda cpu --out logs/timing/timing

bootstrap reads <log_root>/<run>/<set>_r<R>.csv (evaluate.py) for R = 0 and 15; cases are
resampled with replacement, every run with the same indices, so run differences are paired.

select: the count of a network is accepted when its confidence is at least a threshold, otherwise the
network goes to the solver. Learn then Test with Bonferroni over the fixed grid 0.95, 0.90, ..., 0.00:
H0 "P(count wrong | accepted) > alpha" is tested at each threshold with the exact binomial p-value at
level delta / len(GRID); the lowest rejected threshold is kept (none: defer everything). Calibration
set of each test set: cal_<shape>, generated like test_<shape> with other seeds. AURC is the mean
selective risk over all coverages of the test risk-coverage curve.

timing: every case solved on its own (batch 1). pipeline_r*: one model; ensemble_r*: three; R Newton
steps per SCC; the time covers decomposition, network calls and assembly. whole_r*: whole-network
baseline. solver_r8/32/128: one round of the label solver with that many random seeds;
