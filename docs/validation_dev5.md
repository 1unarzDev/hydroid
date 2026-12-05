cells 2920: ok 2809, failed 111

## Failures

- ('twin_bow_boat', 'standard', 'thrusters', 'reversed_thruster', "KeyError: 'leak_hyd'"): 5
- ('twin_bow_boat', 'standard', 'thrusters', 'reversed_readback', "KeyError: 'leak_hyd'"): 5
- ('vectored6_boat', 'standard', 'thrusters', 'reversed_thruster', "KeyError: 'leak_hyd'"): 5
- ('vectored6_boat', 'standard', 'thrusters', 'reversed_readback', "KeyError: 'leak_hyd'"): 5
- ('torpedo_fins', 'standard', 'thrusters', 'reversed_thruster', "KeyError: 'leak_hyd'"): 5
- ('torpedo_fins', 'standard', 'thrusters', 'reversed_readback', "KeyError: 'leak_hyd'"): 5
- ('azimuth_boat', 'standard', 'thrusters', 'reversed_thruster', "KeyError: 'leak_hyd'"): 5
- ('azimuth_boat', 'standard', 'thrusters', 'reversed_readback', "KeyError: 'leak_hyd'"): 5
- ('rudder_boat', 'standard', 'thrusters', 'reversed_thruster', "KeyError: 'leak_hyd'"): 5
- ('rudder_boat', 'standard', 'thrusters', 'reversed_readback', "KeyError: 'leak_hyd'"): 5
- ('bluerov2_heavy', 'standard', 'thrusters', 'reversed_thruster', "KeyError: 'leak_hyd'"): 5
- ('bluerov2_heavy', 'standard', 'thrusters', 'reversed_readback', "KeyError: 'leak_hyd'"): 5
- ('torpedo_bow', 'standard', 'thrusters', 'reversed_thruster', "KeyError: 'leak_hyd'"): 5
- ('torpedo_bow', 'standard', 'thrusters', 'reversed_readback', "KeyError: 'leak_hyd'"): 5
- ('diff_boat', 'standard', 'thrusters', 'reversed_thruster', "KeyError: 'leak_hyd'"): 5
- ('diff_boat', 'standard', 'thrusters', 'reversed_readback', "KeyError: 'leak_hyd'"): 5
- ('table_boat', 'standard', 'thrusters', 'reversed_thruster', "KeyError: 'leak_hyd'"): 5
- ('table_boat', 'standard', 'thrusters', 'reversed_readback', "KeyError: 'leak_hyd'"): 5
- ('omni_boat', 'standard', 'thrusters', 'reversed_thruster', "KeyError: 'leak_hyd'"): 5
- ('omni_boat', 'standard', 'thrusters', 'reversed_readback', "KeyError: 'leak_hyd'"): 5

## Correction (G1, G2, G5): median leakage, no ablation

| vehicle | plan | path | n | cross raw | cross hydroid (90 % CI) | cross ladder | ratio | still raw | still hydroid | still ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| azimuth_boat | manual | body/effort | 10 | 0.094 | 0.094 (0.087-0.107) | nan | 1.00 | 0.015 | 0.015 | 1.00 |
| azimuth_boat | manual | body/thrust | 10 | 0.184 | 0.078 (0.068-0.114) | nan | 0.42 | 0.015 | 0.015 | 1.00 |
| azimuth_boat | manual | thrusters/effort | 10 | 0.094 | 0.015 (0.006-0.032) | nan | 0.16 | 0.015 | 0.000 | 0.03 |
| azimuth_boat | manual | thrusters/thrust | 10 | 0.184 | 0.169 (0.165-0.185) | nan | 0.92 | 0.015 | 0.013 | 0.87 |
| azimuth_boat | manual_hh | body/effort | 10 | 0.094 | 0.094 (0.087-0.107) | nan | 1.00 | 0.015 | 0.015 | 1.00 |
| azimuth_boat | manual_hh | body/thrust | 10 | 0.184 | 0.076 (0.059-0.090) | nan | 0.41 | 0.015 | 0.015 | 1.00 |
| azimuth_boat | manual_hh | thrusters/effort | 10 | 0.094 | 0.015 (0.006-0.032) | nan | 0.16 | 0.015 | 0.001 | 0.04 |
| azimuth_boat | manual_hh | thrusters/thrust | 10 | 0.184 | 0.168 (0.154-0.171) | nan | 0.91 | 0.015 | 0.011 | 0.72 |
| azimuth_boat | quick | body/effort | 10 | 0.094 | 0.094 (0.088-0.108) | 0.095 | 1.00 | 0.015 | 0.015 | 1.00 |
| azimuth_boat | quick | body/thrust | 10 | 0.184 | 0.103 (0.084-0.110) | 0.114 | 0.56 | 0.015 | 0.015 | 1.00 |
| azimuth_boat | quick | thrusters/effort | 10 | 0.094 | 0.014 (0.007-0.033) | 0.095 | 0.15 | 0.015 | 0.000 | 0.03 |
| azimuth_boat | quick | thrusters/thrust | 10 | 0.184 | 0.019 (0.006-0.037) | 0.114 | 0.11 | 0.015 | 0.002 | 0.13 |
| azimuth_boat | standard | body/effort | 10 | 0.094 | 0.094 (0.088-0.108) | nan | 1.00 | 0.015 | 0.015 | 1.00 |
| azimuth_boat | standard | body/thrust | 10 | 0.184 | 0.101 (0.085-0.111) | nan | 0.55 | 0.015 | 0.015 | 1.00 |
| azimuth_boat | standard | thrusters/effort | 10 | 0.094 | 0.015 (0.008-0.033) | nan | 0.16 | 0.015 | 0.000 | 0.03 |
| azimuth_boat | standard | thrusters/thrust | 10 | 0.184 | 0.019 (0.006-0.036) | nan | 0.11 | 0.015 | 0.002 | 0.11 |
| bluerov2_heavy | manual | body/effort | 10 | 0.045 | 0.045 (0.042-0.058) | nan | 1.00 | 0.003 | 0.003 | 1.00 |
| bluerov2_heavy | manual | body/thrust | 10 | 0.078 | 0.050 (0.031-0.071) | nan | 0.65 | 0.003 | 0.003 | 0.93 |
| bluerov2_heavy | manual | thrusters/effort | 10 | 0.045 | 0.010 (0.008-0.020) | nan | 0.22 | 0.003 | 0.001 | 0.30 |
| bluerov2_heavy | manual | thrusters/thrust | 10 | 0.078 | 0.012 (0.011-0.027) | nan | 0.16 | 0.003 | 0.001 | 0.30 |
| bluerov2_heavy | manual_hh | body/effort | 10 | 0.045 | 0.045 (0.042-0.058) | nan | 1.00 | 0.003 | 0.003 | 1.00 |
| bluerov2_heavy | manual_hh | body/thrust | 10 | 0.078 | 0.069 (0.039-0.078) | nan | 0.88 | 0.003 | 0.002 | 0.90 |
| bluerov2_heavy | manual_hh | thrusters/effort | 10 | 0.045 | 0.010 (0.009-0.021) | nan | 0.23 | 0.003 | 0.001 | 0.30 |
| bluerov2_heavy | manual_hh | thrusters/thrust | 10 | 0.078 | 0.011 (0.007-0.028) | nan | 0.14 | 0.003 | 0.001 | 0.37 |
| bluerov2_heavy | optimized | body/effort | 9 | 0.043 | 0.043 (0.042-0.051) | nan | 1.00 | 0.003 | 0.003 | 1.00 |
| bluerov2_heavy | optimized | body/thrust | 10 | 0.078 | 0.026 (0.023-0.038) | nan | 0.33 | 0.003 | 0.003 | 1.00 |
| bluerov2_heavy | optimized | thrusters/effort | 10 | 0.045 | 0.011 (0.007-0.015) | nan | 0.24 | 0.003 | 0.001 | 0.34 |
| bluerov2_heavy | optimized | thrusters/thrust | 10 | 0.078 | 0.015 (0.006-0.021) | nan | 0.19 | 0.003 | 0.001 | 0.21 |
| bluerov2_heavy | quick | body/effort | 10 | 0.045 | 0.045 (0.042-0.058) | 0.038 | 1.00 | 0.003 | 0.003 | 1.00 |
| bluerov2_heavy | quick | body/thrust | 10 | 0.078 | 0.030 (0.025-0.045) | 0.053 | 0.38 | 0.003 | 0.002 | 0.90 |
| bluerov2_heavy | quick | thrusters/effort | 10 | 0.045 | 0.017 (0.007-0.022) | 0.038 | 0.37 | 0.003 | 0.001 | 0.29 |
| bluerov2_heavy | quick | thrusters/thrust | 10 | 0.078 | 0.014 (0.010-0.022) | 0.053 | 0.18 | 0.003 | 0.001 | 0.26 |
| bluerov2_heavy | standard | body/effort | 10 | 0.045 | 0.045 (0.042-0.058) | nan | 1.00 | 0.003 | 0.003 | 1.00 |
| bluerov2_heavy | standard | body/thrust | 10 | 0.078 | 0.027 (0.023-0.043) | nan | 0.34 | 0.003 | 0.003 | 1.00 |
| bluerov2_heavy | standard | thrusters/effort | 10 | 0.045 | 0.009 (0.006-0.013) | nan | 0.20 | 0.003 | 0.001 | 0.42 |
| bluerov2_heavy | standard | thrusters/thrust | 10 | 0.078 | 0.014 (0.008-0.023) | nan | 0.18 | 0.003 | 0.001 | 0.19 |
| diff_boat | manual | body/effort | 10 | 0.071 | 0.071 (0.062-0.080) | nan | 1.00 | 0.013 | 0.013 | 1.00 |
| diff_boat | manual | body/thrust | 10 | 0.116 | 0.019 (0.015-0.028) | nan | 0.17 | 0.013 | 0.001 | 0.10 |
| diff_boat | manual | thrusters/effort | 10 | 0.071 | 0.004 (0.004-0.008) | nan | 0.06 | 0.013 | 0.000 | 0.02 |
| diff_boat | manual | thrusters/thrust | 10 | 0.116 | 0.005 (0.004-0.008) | nan | 0.04 | 0.013 | 0.000 | 0.03 |
| diff_boat | manual_hh | body/effort | 10 | 0.071 | 0.071 (0.062-0.080) | nan | 1.00 | 0.013 | 0.013 | 1.00 |
| diff_boat | manual_hh | body/thrust | 10 | 0.116 | 0.012 (0.011-0.019) | nan | 0.11 | 0.013 | 0.001 | 0.11 |
| diff_boat | manual_hh | thrusters/effort | 10 | 0.071 | 0.009 (0.005-0.055) | nan | 0.12 | 0.013 | 0.001 | 0.07 |
| diff_boat | manual_hh | thrusters/thrust | 10 | 0.116 | 0.006 (0.005-0.008) | nan | 0.05 | 0.013 | 0.001 | 0.05 |
| diff_boat | optimized | body/effort | 10 | 0.071 | 0.071 (0.062-0.080) | nan | 1.00 | 0.013 | 0.013 | 1.00 |
| diff_boat | optimized | body/thrust | 10 | 0.116 | 0.025 (0.021-0.040) | nan | 0.21 | 0.013 | 0.002 | 0.13 |
| diff_boat | optimized | thrusters/effort | 10 | 0.071 | 0.003 (0.002-0.007) | nan | 0.05 | 0.013 | 0.000 | 0.02 |
| diff_boat | optimized | thrusters/thrust | 10 | 0.116 | 0.006 (0.003-0.008) | nan | 0.05 | 0.013 | 0.000 | 0.02 |
| diff_boat | quick | body/effort | 10 | 0.071 | 0.071 (0.062-0.080) | 0.037 | 1.00 | 0.013 | 0.013 | 1.00 |
| diff_boat | quick | body/thrust | 10 | 0.116 | 0.023 (0.019-0.036) | 0.072 | 0.20 | 0.013 | 0.002 | 0.15 |
| diff_boat | quick | thrusters/effort | 10 | 0.071 | 0.005 (0.004-0.008) | 0.037 | 0.07 | 0.013 | 0.000 | 0.02 |
| diff_boat | quick | thrusters/thrust | 10 | 0.116 | 0.006 (0.004-0.009) | 0.072 | 0.06 | 0.013 | 0.000 | 0.03 |
| diff_boat | standard | body/effort | 10 | 0.071 | 0.071 (0.062-0.080) | nan | 1.00 | 0.013 | 0.013 | 1.00 |
| diff_boat | standard | body/thrust | 10 | 0.116 | 0.024 (0.020-0.038) | nan | 0.21 | 0.013 | 0.002 | 0.15 |
| diff_boat | standard | thrusters/effort | 10 | 0.071 | 0.005 (0.003-0.008) | nan | 0.07 | 0.013 | 0.000 | 0.02 |
| diff_boat | standard | thrusters/thrust | 10 | 0.116 | 0.006 (0.005-0.010) | nan | 0.05 | 0.013 | 0.000 | 0.02 |
| omni_boat | manual | body/effort | 10 | 0.042 | 0.042 (0.033-0.047) | nan | 1.00 | 0.010 | 0.010 | 1.00 |
| omni_boat | manual | body/thrust | 10 | 0.069 | 0.027 (0.021-0.029) | nan | 0.40 | 0.010 | 0.002 | 0.20 |
| omni_boat | manual | thrusters/effort | 10 | 0.042 | 0.004 (0.003-0.007) | nan | 0.09 | 0.010 | 0.000 | 0.04 |
| omni_boat | manual | thrusters/thrust | 10 | 0.069 | 0.006 (0.004-0.008) | nan | 0.08 | 0.010 | 0.000 | 0.03 |
| omni_boat | manual_hh | body/effort | 10 | 0.042 | 0.042 (0.034-0.047) | nan | 1.00 | 0.010 | 0.010 | 1.00 |
| omni_boat | manual_hh | body/thrust | 10 | 0.069 | 0.029 (0.022-0.033) | nan | 0.42 | 0.010 | 0.002 | 0.16 |
| omni_boat | manual_hh | thrusters/effort | 10 | 0.042 | 0.005 (0.004-0.008) | nan | 0.11 | 0.010 | 0.000 | 0.03 |
| omni_boat | manual_hh | thrusters/thrust | 10 | 0.069 | 0.006 (0.005-0.008) | nan | 0.08 | 0.010 | 0.000 | 0.03 |
| omni_boat | optimized | body/effort | 10 | 0.042 | 0.042 (0.033-0.047) | nan | 1.00 | 0.010 | 0.010 | 1.00 |
| omni_boat | optimized | body/thrust | 10 | 0.069 | 0.017 (0.015-0.022) | nan | 0.25 | 0.010 | 0.002 | 0.17 |
| omni_boat | optimized | thrusters/effort | 10 | 0.042 | 0.004 (0.003-0.005) | nan | 0.09 | 0.010 | 0.000 | 0.04 |
| omni_boat | optimized | thrusters/thrust | 10 | 0.069 | 0.006 (0.005-0.009) | nan | 0.09 | 0.010 | 0.000 | 0.05 |
| omni_boat | quick | body/effort | 10 | 0.042 | 0.042 (0.033-0.047) | 0.031 | 1.00 | 0.010 | 0.010 | 1.00 |
| omni_boat | quick | body/thrust | 10 | 0.069 | 0.017 (0.015-0.022) | 0.039 | 0.25 | 0.010 | 0.001 | 0.13 |
| omni_boat | quick | thrusters/effort | 10 | 0.042 | 0.004 (0.004-0.006) | 0.031 | 0.10 | 0.010 | 0.001 | 0.06 |
| omni_boat | quick | thrusters/thrust | 10 | 0.069 | 0.006 (0.005-0.009) | 0.039 | 0.09 | 0.010 | 0.001 | 0.05 |
| omni_boat | standard | body/effort | 10 | 0.042 | 0.042 (0.033-0.047) | nan | 1.00 | 0.010 | 0.010 | 1.00 |
| omni_boat | standard | body/thrust | 10 | 0.069 | 0.017 (0.015-0.021) | nan | 0.25 | 0.010 | 0.002 | 0.16 |
| omni_boat | standard | thrusters/effort | 10 | 0.042 | 0.005 (0.003-0.005) | nan | 0.11 | 0.010 | 0.001 | 0.06 |
| omni_boat | standard | thrusters/thrust | 10 | 0.069 | 0.008 (0.006-0.012) | nan | 0.11 | 0.010 | 0.000 | 0.05 |
| pvc_sub | manual | body/effort | 10 | 0.057 | 0.057 (0.040-0.061) | nan | 1.00 | 0.015 | 0.015 | 1.00 |
| pvc_sub | manual | body/thrust | 10 | 0.087 | 0.065 (0.043-0.088) | nan | 0.75 | 0.015 | 0.005 | 0.37 |
| pvc_sub | manual | thrusters/effort | 10 | 0.057 | 0.011 (0.007-0.053) | nan | 0.20 | 0.015 | 0.004 | 0.25 |
| pvc_sub | manual | thrusters/thrust | 10 | 0.087 | 0.036 (0.012-0.078) | nan | 0.41 | 0.015 | 0.003 | 0.17 |
| pvc_sub | manual_hh | body/effort | 10 | 0.057 | 0.057 (0.040-0.061) | nan | 1.00 | 0.015 | 0.015 | 1.00 |
| pvc_sub | manual_hh | body/thrust | 10 | 0.087 | 0.043 (0.037-0.093) | nan | 0.50 | 0.015 | 0.005 | 0.36 |
| pvc_sub | manual_hh | thrusters/effort | 10 | 0.057 | 0.014 (0.006-0.055) | nan | 0.24 | 0.015 | 0.004 | 0.30 |
| pvc_sub | manual_hh | thrusters/thrust | 10 | 0.087 | 0.037 (0.013-0.078) | nan | 0.43 | 0.015 | 0.002 | 0.17 |
| pvc_sub | optimized | body/effort | 10 | 0.057 | 0.057 (0.042-0.061) | nan | 1.00 | 0.015 | 0.015 | 1.00 |
| pvc_sub | optimized | body/thrust | 10 | 0.087 | 0.033 (0.025-0.047) | nan | 0.38 | 0.015 | 0.003 | 0.22 |
| pvc_sub | optimized | thrusters/effort | 10 | 0.057 | 0.009 (0.006-0.028) | nan | 0.17 | 0.015 | 0.003 | 0.20 |
| pvc_sub | optimized | thrusters/thrust | 10 | 0.087 | 0.013 (0.010-0.037) | nan | 0.15 | 0.015 | 0.002 | 0.12 |
| pvc_sub | quick | body/effort | 10 | 0.057 | 0.057 (0.040-0.061) | 0.068 | 1.00 | 0.015 | 0.015 | 1.00 |
| pvc_sub | quick | body/thrust | 10 | 0.087 | 0.064 (0.039-0.092) | 0.079 | 0.73 | 0.015 | 0.004 | 0.25 |
| pvc_sub | quick | thrusters/effort | 10 | 0.057 | 0.022 (0.008-0.053) | 0.068 | 0.39 | 0.015 | 0.004 | 0.29 |
| pvc_sub | quick | thrusters/thrust | 10 | 0.087 | 0.020 (0.009-0.079) | 0.079 | 0.23 | 0.015 | 0.002 | 0.11 |
| pvc_sub | standard | body/effort | 10 | 0.057 | 0.057 (0.040-0.061) | nan | 1.00 | 0.015 | 0.015 | 1.00 |
| pvc_sub | standard | body/thrust | 10 | 0.087 | 0.036 (0.026-0.074) | nan | 0.41 | 0.015 | 0.003 | 0.23 |
| pvc_sub | standard | thrusters/effort | 10 | 0.057 | 0.016 (0.007-0.046) | nan | 0.28 | 0.015 | 0.004 | 0.27 |
| pvc_sub | standard | thrusters/thrust | 10 | 0.087 | 0.017 (0.009-0.059) | nan | 0.19 | 0.015 | 0.002 | 0.11 |
| rudder_boat | manual | body/effort | 10 | 0.047 | 0.047 (0.023-0.054) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | manual | body/thrust | 10 | 0.052 | 0.052 (0.031-0.062) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | manual | thrusters/effort | 10 | 0.047 | 0.047 (0.023-0.054) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | manual | thrusters/thrust | 10 | 0.052 | 0.052 (0.031-0.062) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | manual_hh | body/effort | 10 | 0.047 | 0.047 (0.023-0.054) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | manual_hh | body/thrust | 10 | 0.052 | 0.052 (0.031-0.062) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | manual_hh | thrusters/effort | 10 | 0.047 | 0.047 (0.023-0.054) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | manual_hh | thrusters/thrust | 10 | 0.052 | 0.052 (0.031-0.062) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | quick | body/effort | 10 | 0.047 | 0.047 (0.031-0.054) | 0.047 | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | quick | body/thrust | 10 | 0.052 | 0.052 (0.035-0.062) | 0.052 | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | quick | thrusters/effort | 10 | 0.047 | 0.047 (0.031-0.054) | 0.047 | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | quick | thrusters/thrust | 10 | 0.052 | 0.052 (0.035-0.062) | 0.052 | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | standard | body/effort | 10 | 0.047 | 0.047 (0.023-0.054) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | standard | body/thrust | 10 | 0.052 | 0.052 (0.035-0.062) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | standard | thrusters/effort | 10 | 0.047 | 0.047 (0.031-0.054) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| rudder_boat | standard | thrusters/thrust | 10 | 0.052 | 0.052 (0.035-0.062) | nan | 1.00 | 0.037 | 0.037 | 1.00 |
| table_boat | manual | body/effort | 10 | 0.055 | 0.055 (0.040-0.061) | nan | 1.00 | 0.010 | 0.010 | 1.00 |
| table_boat | manual | body/thrust | 10 | 0.079 | 0.071 (0.055-0.085) | nan | 0.90 | 0.010 | 0.010 | 1.00 |
| table_boat | manual | thrusters/effort | 10 | 0.055 | 0.006 (0.005-0.013) | nan | 0.11 | 0.010 | 0.001 | 0.08 |
| table_boat | manual | thrusters/thrust | 10 | 0.079 | 0.011 (0.008-0.017) | nan | 0.14 | 0.010 | 0.001 | 0.15 |
| table_boat | manual_hh | body/effort | 10 | 0.055 | 0.055 (0.040-0.061) | nan | 1.00 | 0.010 | 0.010 | 1.00 |
| table_boat | manual_hh | body/thrust | 10 | 0.079 | 0.071 (0.055-0.085) | nan | 0.90 | 0.010 | 0.010 | 1.00 |
| table_boat | manual_hh | thrusters/effort | 10 | 0.055 | 0.010 (0.006-0.018) | nan | 0.17 | 0.010 | 0.001 | 0.05 |
| table_boat | manual_hh | thrusters/thrust | 10 | 0.079 | 0.012 (0.009-0.015) | nan | 0.15 | 0.010 | 0.002 | 0.17 |
| table_boat | quick | body/effort | 10 | 0.055 | 0.055 (0.040-0.061) | 0.036 | 1.00 | 0.010 | 0.010 | 1.00 |
| table_boat | quick | body/thrust | 10 | 0.079 | 0.079 (0.055-0.086) | 0.033 | 1.00 | 0.010 | 0.010 | 1.00 |
| table_boat | quick | thrusters/effort | 10 | 0.055 | 0.009 (0.007-0.012) | 0.036 | 0.17 | 0.010 | 0.001 | 0.08 |
| table_boat | quick | thrusters/thrust | 10 | 0.079 | 0.011 (0.008-0.018) | 0.033 | 0.13 | 0.010 | 0.001 | 0.12 |
| table_boat | standard | body/effort | 10 | 0.055 | 0.055 (0.040-0.061) | nan | 1.00 | 0.010 | 0.010 | 1.00 |
| table_boat | standard | body/thrust | 10 | 0.079 | 0.079 (0.055-0.086) | nan | 1.00 | 0.010 | 0.010 | 1.00 |
| table_boat | standard | thrusters/effort | 10 | 0.055 | 0.008 (0.005-0.012) | nan | 0.15 | 0.010 | 0.001 | 0.07 |
| table_boat | standard | thrusters/thrust | 10 | 0.079 | 0.012 (0.009-0.017) | nan | 0.15 | 0.010 | 0.001 | 0.13 |
| torpedo_bow | manual | body/effort | 10 | 0.111 | 0.111 (0.054-0.160) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | manual | body/thrust | 10 | 0.127 | 0.127 (0.076-0.175) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | manual | thrusters/effort | 10 | 0.111 | 0.111 (0.054-0.160) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | manual | thrusters/thrust | 10 | 0.127 | 0.127 (0.076-0.175) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | manual_hh | body/effort | 10 | 0.111 | 0.111 (0.050-0.166) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | manual_hh | body/thrust | 10 | 0.127 | 0.127 (0.051-0.179) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | manual_hh | thrusters/effort | 10 | 0.111 | 0.111 (0.050-0.166) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | manual_hh | thrusters/thrust | 10 | 0.127 | 0.127 (0.051-0.179) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | optimized | body/effort | 10 | 0.111 | 0.111 (0.054-0.166) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | optimized | body/thrust | 10 | 0.127 | 0.127 (0.075-0.178) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | optimized | thrusters/effort | 10 | 0.111 | 0.111 (0.053-0.163) | nan | 1.00 | 0.089 | 0.088 | 1.00 |
| torpedo_bow | optimized | thrusters/thrust | 10 | 0.127 | 0.127 (0.073-0.176) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | quick | body/effort | 10 | 0.111 | 0.111 (0.054-0.160) | 0.111 | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | quick | body/thrust | 10 | 0.127 | 0.127 (0.076-0.175) | 0.127 | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | quick | thrusters/effort | 10 | 0.111 | 0.111 (0.056-0.158) | 0.111 | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | quick | thrusters/thrust | 10 | 0.127 | 0.127 (0.077-0.173) | 0.127 | 1.00 | 0.089 | 0.088 | 1.00 |
| torpedo_bow | standard | body/effort | 10 | 0.111 | 0.111 (0.054-0.160) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | standard | body/thrust | 10 | 0.127 | 0.127 (0.076-0.175) | nan | 1.00 | 0.089 | 0.089 | 1.00 |
| torpedo_bow | standard | thrusters/effort | 10 | 0.111 | 0.111 (0.053-0.158) | nan | 1.00 | 0.089 | 0.088 | 1.00 |
| torpedo_bow | standard | thrusters/thrust | 10 | 0.127 | 0.127 (0.077-0.173) | nan | 1.00 | 0.089 | 0.088 | 1.00 |
| torpedo_fins | manual | body/effort | 10 | 0.258 | 0.258 (0.175-0.272) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | manual | body/thrust | 10 | 0.291 | 0.291 (0.205-0.313) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | manual | thrusters/effort | 10 | 0.258 | 0.258 (0.175-0.272) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | manual | thrusters/thrust | 10 | 0.291 | 0.291 (0.205-0.313) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | manual_hh | body/effort | 10 | 0.258 | 0.258 (0.175-0.272) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | manual_hh | body/thrust | 10 | 0.291 | 0.291 (0.205-0.313) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | manual_hh | thrusters/effort | 10 | 0.258 | 0.258 (0.175-0.272) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | manual_hh | thrusters/thrust | 10 | 0.291 | 0.291 (0.205-0.313) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | quick | body/effort | 10 | 0.258 | 0.258 (0.146-0.272) | 0.258 | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | quick | body/thrust | 10 | 0.291 | 0.291 (0.165-0.313) | 0.291 | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | quick | thrusters/effort | 10 | 0.258 | 0.258 (0.146-0.272) | 0.258 | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | quick | thrusters/thrust | 10 | 0.291 | 0.291 (0.165-0.313) | 0.291 | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | standard | body/effort | 10 | 0.258 | 0.258 (0.175-0.272) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | standard | body/thrust | 10 | 0.291 | 0.291 (0.205-0.313) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | standard | thrusters/effort | 10 | 0.258 | 0.258 (0.146-0.272) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| torpedo_fins | standard | thrusters/thrust | 10 | 0.291 | 0.291 (0.165-0.313) | nan | 1.00 | 0.202 | 0.202 | 1.00 |
| twin_bow_boat | manual | body/effort | 10 | 0.098 | 0.098 (0.071-0.114) | nan | 1.00 | 0.054 | 0.054 | 1.00 |
| twin_bow_boat | manual | body/thrust | 10 | 0.143 | 0.055 (0.047-0.061) | nan | 0.39 | 0.054 | 0.008 | 0.15 |
| twin_bow_boat | manual | thrusters/effort | 10 | 0.098 | 0.038 (0.008-0.056) | nan | 0.39 | 0.054 | 0.001 | 0.02 |
| twin_bow_boat | manual | thrusters/thrust | 10 | 0.143 | 0.039 (0.009-0.059) | nan | 0.27 | 0.054 | 0.001 | 0.02 |
| twin_bow_boat | manual_hh | body/effort | 10 | 0.098 | 0.098 (0.071-0.114) | nan | 1.00 | 0.054 | 0.054 | 1.00 |
| twin_bow_boat | manual_hh | body/thrust | 10 | 0.143 | 0.052 (0.046-0.069) | nan | 0.37 | 0.054 | 0.010 | 0.18 |
| twin_bow_boat | manual_hh | thrusters/effort | 10 | 0.098 | 0.035 (0.007-0.064) | nan | 0.36 | 0.054 | 0.002 | 0.04 |
| twin_bow_boat | manual_hh | thrusters/thrust | 10 | 0.143 | 0.039 (0.010-0.088) | nan | 0.28 | 0.054 | 0.001 | 0.01 |
| twin_bow_boat | optimized | body/effort | 10 | 0.098 | 0.098 (0.071-0.112) | nan | 1.00 | 0.054 | 0.054 | 1.00 |
| twin_bow_boat | optimized | body/thrust | 10 | 0.143 | 0.075 (0.061-0.090) | nan | 0.53 | 0.054 | 0.007 | 0.13 |
| twin_bow_boat | optimized | thrusters/effort | 10 | 0.098 | 0.039 (0.007-0.059) | nan | 0.40 | 0.054 | 0.001 | 0.02 |
| twin_bow_boat | optimized | thrusters/thrust | 10 | 0.143 | 0.039 (0.009-0.060) | nan | 0.27 | 0.054 | 0.002 | 0.04 |
| twin_bow_boat | quick | body/effort | 10 | 0.098 | 0.098 (0.071-0.114) | 0.085 | 1.00 | 0.054 | 0.054 | 1.00 |
| twin_bow_boat | quick | body/thrust | 10 | 0.143 | 0.072 (0.060-0.094) | 0.150 | 0.51 | 0.054 | 0.008 | 0.14 |
| twin_bow_boat | quick | thrusters/effort | 10 | 0.098 | 0.037 (0.007-0.058) | 0.085 | 0.38 | 0.054 | 0.002 | 0.03 |
| twin_bow_boat | quick | thrusters/thrust | 10 | 0.143 | 0.038 (0.007-0.062) | 0.150 | 0.27 | 0.054 | 0.003 | 0.05 |
| twin_bow_boat | standard | body/effort | 10 | 0.098 | 0.098 (0.071-0.114) | nan | 1.00 | 0.054 | 0.054 | 1.00 |
| twin_bow_boat | standard | body/thrust | 10 | 0.143 | 0.075 (0.062-0.093) | nan | 0.53 | 0.054 | 0.008 | 0.14 |
| twin_bow_boat | standard | thrusters/effort | 10 | 0.098 | 0.038 (0.008-0.058) | nan | 0.39 | 0.054 | 0.001 | 0.02 |
| twin_bow_boat | standard | thrusters/thrust | 10 | 0.143 | 0.038 (0.007-0.062) | nan | 0.27 | 0.054 | 0.003 | 0.06 |
| vectored6_boat | manual | body/effort | 10 | 0.043 | 0.043 (0.036-0.052) | nan | 1.00 | 0.021 | 0.021 | 1.00 |
| vectored6_boat | manual | body/thrust | 10 | 0.069 | 0.022 (0.018-0.027) | nan | 0.32 | 0.021 | 0.005 | 0.23 |
| vectored6_boat | manual | thrusters/effort | 10 | 0.043 | 0.006 (0.005-0.007) | nan | 0.14 | 0.021 | 0.000 | 0.01 |
| vectored6_boat | manual | thrusters/thrust | 10 | 0.069 | 0.007 (0.006-0.010) | nan | 0.10 | 0.021 | 0.000 | 0.02 |
| vectored6_boat | manual_hh | body/effort | 10 | 0.043 | 0.043 (0.036-0.052) | nan | 1.00 | 0.021 | 0.021 | 1.00 |
| vectored6_boat | manual_hh | body/thrust | 10 | 0.069 | 0.023 (0.017-0.048) | nan | 0.33 | 0.021 | 0.004 | 0.20 |
| vectored6_boat | manual_hh | thrusters/effort | 10 | 0.043 | 0.005 (0.004-0.008) | nan | 0.12 | 0.021 | 0.000 | 0.01 |
| vectored6_boat | manual_hh | thrusters/thrust | 10 | 0.069 | 0.009 (0.006-0.012) | nan | 0.13 | 0.021 | 0.000 | 0.02 |
| vectored6_boat | optimized | body/effort | 10 | 0.043 | 0.043 (0.036-0.051) | nan | 1.00 | 0.021 | 0.021 | 1.00 |
| vectored6_boat | optimized | body/thrust | 10 | 0.069 | 0.020 (0.017-0.022) | nan | 0.28 | 0.021 | 0.002 | 0.08 |
| vectored6_boat | optimized | thrusters/effort | 10 | 0.043 | 0.005 (0.003-0.006) | nan | 0.11 | 0.021 | 0.000 | 0.01 |
| vectored6_boat | optimized | thrusters/thrust | 10 | 0.069 | 0.005 (0.004-0.009) | nan | 0.08 | 0.021 | 0.001 | 0.03 |
| vectored6_boat | quick | body/effort | 10 | 0.043 | 0.043 (0.036-0.052) | 0.038 | 1.00 | 0.021 | 0.021 | 1.00 |
| vectored6_boat | quick | body/thrust | 10 | 0.069 | 0.022 (0.020-0.031) | 0.049 | 0.31 | 0.021 | 0.001 | 0.05 |
| vectored6_boat | quick | thrusters/effort | 10 | 0.043 | 0.006 (0.005-0.019) | 0.038 | 0.15 | 0.021 | 0.001 | 0.03 |
| vectored6_boat | quick | thrusters/thrust | 10 | 0.069 | 0.007 (0.006-0.009) | 0.049 | 0.10 | 0.021 | 0.000 | 0.02 |
| vectored6_boat | standard | body/effort | 10 | 0.043 | 0.043 (0.036-0.052) | nan | 1.00 | 0.021 | 0.021 | 1.00 |
| vectored6_boat | standard | body/thrust | 10 | 0.069 | 0.019 (0.017-0.020) | nan | 0.28 | 0.021 | 0.001 | 0.07 |
| vectored6_boat | standard | thrusters/effort | 10 | 0.043 | 0.005 (0.004-0.007) | nan | 0.12 | 0.021 | 0.001 | 0.02 |
| vectored6_boat | standard | thrusters/thrust | 10 | 0.069 | 0.007 (0.005-0.008) | nan | 0.10 | 0.021 | 0.000 | 0.02 |

## Prediction (G3): median NRMSE u, v, r

| vehicle | path | u | v | r |
|---|---|---|---|---|
| azimuth_boat | body | nan | nan | nan |
| azimuth_boat | thrusters | 0.05 | 0.06 | 0.07 |
| bluerov2_heavy | body | 0.36 | 0.36 | 0.53 |
| bluerov2_heavy | thrusters | 0.07 | 0.08 | 0.07 |
| diff_boat | body | 0.32 | 0.51 | 0.32 |
| diff_boat | thrusters | 0.05 | 0.12 | 0.06 |
| omni_boat | body | 0.32 | 0.33 | 0.38 |
| omni_boat | thrusters | 0.05 | 0.06 | 0.07 |
| pvc_sub | body | 0.44 | 0.41 | 0.50 |
| pvc_sub | thrusters | 0.05 | 0.06 | 0.08 |
| rudder_boat | body | 0.31 | 0.36 | 0.41 |
| rudder_boat | thrusters | 0.04 | 0.04 | 0.06 |
| table_boat | body | 0.34 | 0.34 | 0.34 |
| table_boat | thrusters | 0.05 | 0.06 | 0.07 |
| torpedo_bow | body | 0.31 | 0.32 | 0.37 |
| torpedo_bow | thrusters | 0.04 | 0.04 | 0.07 |
| torpedo_fins | body | 0.48 | 0.39 | 1.38 |
| torpedo_fins | thrusters | 0.05 | 0.05 | 0.06 |
| twin_bow_boat | body | 0.49 | 0.74 | 0.75 |
| twin_bow_boat | thrusters | 0.04 | 0.04 | 0.05 |
| vectored6_boat | body | 0.39 | 0.40 | 0.39 |
| vectored6_boat | thrusters | 0.05 | 0.05 | 0.07 |

## Coverage (G4): share with z < 1.645

| quantity | path | n | coverage | median z |
|---|---|---|---|---|
| bias_yaw | body | 1349 | 0.78 | 0.61 |
| bias_yaw | none | 55 | 1.00 | 0.26 |
| bias_yaw | thrusters | 1405 | 0.94 | 0.33 |
| cgy | thrusters | 1405 | 0.93 | 0.38 |
| fnet | body | 499 | 0.99 | 0.19 |
| fnet | none | 20 | 1.00 | 0.16 |
| fnet | thrusters | 520 | 0.95 | 0.38 |

## Robustness (G6): median cross leakage ratio (hydroid / raw), quick plan

| ablation | path | n | ratio | worst vehicle ratio |
|---|---|---|---|---|
| bollard | thrusters | 55 | 0.17 | torpedo_fins 1.00 |
| dead_thruster | body | 55 | 1.00 | torpedo_fins 1.00 |
| dead_thruster | thrusters | 55 | 0.10 | torpedo_fins 1.00 |
| latency | body | 55 | 1.00 | torpedo_fins 1.00 |
| latency | thrusters | 55 | 0.18 | torpedo_fins 1.00 |
| no_command | none | 55 | 1.00 | diff_boat 1.00 |
| no_current | body | 55 | 1.00 | torpedo_fins 1.00 |
| no_current | thrusters | 55 | 0.21 | torpedo_bow 1.00 |
| no_volt | body | 55 | 1.00 | torpedo_fins 1.00 |
| no_volt | thrusters | 55 | 0.19 | torpedo_fins 1.00 |
| noisy | body | 55 | 1.00 | vectored6_boat 1.00 |
| noisy | thrusters | 55 | 0.85 | rudder_boat 1.00 |
| none | body | 220 | 1.00 | pvc_sub 1.00 |
| none | thrusters | 220 | 0.23 | torpedo_fins 1.00 |
| sag | body | 55 | 1.00 | torpedo_fins 1.00 |
| sag | thrusters | 55 | 0.21 | torpedo_fins 1.00 |

## No crash (G7): 111 of 2920 cells raised (gate 0)

| vehicle | plan | path | failed |
|---|---|---|---|
| azimuth_boat | standard | thrusters | 10 |
| bluerov2_heavy | optimized | body | 1 |
| bluerov2_heavy | standard | thrusters | 10 |
| diff_boat | standard | thrusters | 10 |
| omni_boat | standard | thrusters | 10 |
| pvc_sub | standard | thrusters | 10 |
| rudder_boat | standard | thrusters | 10 |
| table_boat | standard | thrusters | 10 |
| torpedo_bow | standard | thrusters | 10 |
| torpedo_fins | standard | thrusters | 10 |
| twin_bow_boat | standard | thrusters | 10 |
| vectored6_boat | standard | thrusters | 10 |

## Never worse, body path on effort-space mixers (G8): median leakage ratio (gate <= 1.02)

| vehicle | plan | n | cross ratio | still ratio |
|---|---|---|---|---|
| azimuth_boat | manual | 10 | 1.00 | 1.00 |
| azimuth_boat | manual_hh | 10 | 1.00 | 1.00 |
| azimuth_boat | quick | 10 | 1.00 | 1.00 |
| azimuth_boat | standard | 10 | 1.00 | 1.00 |
| bluerov2_heavy | manual | 10 | 1.00 | 1.00 |
| bluerov2_heavy | manual_hh | 10 | 1.00 | 1.00 |
| bluerov2_heavy | optimized | 9 | 1.00 | 1.00 |
| bluerov2_heavy | quick | 10 | 1.00 | 1.00 |
| bluerov2_heavy | standard | 10 | 1.00 | 1.00 |
| diff_boat | manual | 10 | 1.00 | 1.00 |
| diff_boat | manual_hh | 10 | 1.00 | 1.00 |
| diff_boat | optimized | 10 | 1.00 | 1.00 |
| diff_boat | quick | 10 | 1.00 | 1.00 |
| diff_boat | standard | 10 | 1.00 | 1.00 |
| omni_boat | manual | 10 | 1.00 | 1.00 |
| omni_boat | manual_hh | 10 | 1.00 | 1.00 |
| omni_boat | optimized | 10 | 1.00 | 1.00 |
| omni_boat | quick | 10 | 1.00 | 1.00 |
| omni_boat | standard | 10 | 1.00 | 1.00 |
| pvc_sub | manual | 10 | 1.00 | 1.00 |
| pvc_sub | manual_hh | 10 | 1.00 | 1.00 |
| pvc_sub | optimized | 10 | 1.00 | 1.00 |
| pvc_sub | quick | 10 | 1.00 | 1.00 |
| pvc_sub | standard | 10 | 1.00 | 1.00 |
| rudder_boat | manual | 10 | 1.00 | 1.00 |
| rudder_boat | manual_hh | 10 | 1.00 | 1.00 |
| rudder_boat | quick | 10 | 1.00 | 1.00 |
| rudder_boat | standard | 10 | 1.00 | 1.00 |
| table_boat | manual | 10 | 1.00 | 1.00 |
| table_boat | manual_hh | 10 | 1.00 | 1.00 |
| table_boat | quick | 10 | 1.00 | 1.00 |
| table_boat | standard | 10 | 1.00 | 1.00 |
| torpedo_bow | manual | 10 | 1.00 | 1.00 |
| torpedo_bow | manual_hh | 10 | 1.00 | 1.00 |
| torpedo_bow | optimized | 10 | 1.00 | 1.00 |
| torpedo_bow | quick | 10 | 1.00 | 1.00 |
| torpedo_bow | standard | 10 | 1.00 | 1.00 |
| torpedo_fins | manual | 10 | 1.00 | 1.00 |
| torpedo_fins | manual_hh | 10 | 1.00 | 1.00 |
| torpedo_fins | quick | 10 | 1.00 | 1.00 |
| torpedo_fins | standard | 10 | 1.00 | 1.00 |
| twin_bow_boat | manual | 10 | 1.00 | 1.00 |
| twin_bow_boat | manual_hh | 10 | 1.00 | 1.00 |
| twin_bow_boat | optimized | 10 | 1.00 | 1.00 |
| twin_bow_boat | quick | 10 | 1.00 | 1.00 |
| twin_bow_boat | standard | 10 | 1.00 | 1.00 |
| vectored6_boat | manual | 10 | 1.00 | 1.00 |
| vectored6_boat | manual_hh | 10 | 1.00 | 1.00 |
| vectored6_boat | optimized | 10 | 1.00 | 1.00 |
| vectored6_boat | quick | 10 | 1.00 | 1.00 |
| vectored6_boat | standard | 10 | 1.00 | 1.00 |

## Never worse after the gate (G9): share of cells raising leakage by > 0.02 (cross or still)

| vehicle | plan | path | mixer | ablation | n | share > 0.02 | worst rise |
|---|---|---|---|---|---|---|---|
| azimuth_boat | manual | body | thrust | none | 10 | 0.10 | +0.029 |
| torpedo_bow | quick | body | thrust | dead_thruster | 3 | 0.33 | +0.045 |
| twin_bow_boat | manual_hh | thrusters | effort | none | 10 | 0.10 | +0.026 |

all cells: 2809, share > 0.02: 0.001, worst rise +0.045

## Verify decides (G10)

cells 440: wrong decoupling -> revert 0.70 (gate >= 0.95); exported -> revert 0.01 (gate 0); exported that lowers true leakage by >= 0.02 (200 cells) -> keep 0.98 (gate >= 0.90)

## Sign check (G11): reversals caught (gate >= 0.95 per kind), judged ok (gate 0), false alarms on clean cells (gate <= 0.01)

| kind | n | caught | judged ok |
|---|---|---|---|

false alarms: 0 of 380 clean cells (0.000)
