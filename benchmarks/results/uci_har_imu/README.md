# Allan deviation of resting smartphone IMU recordings (UCI HAR)

Produced by `python benchmarks/uci_har_imu_benchmark.py`. Real data: Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). Human Activity Recognition Using Smartphones [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K (CC BY 4.0). Recordings of people lying down, stitched from overlapping windows and pooled over axes and recordings.

| Signal | Recordings | Seconds | tau 0.02 s | tau 0.04 s | tau 0.1 s | tau 0.2 s | tau 0.4 s | tau 1 s | tau 2 s | log-log slope (short tau) |
|---|---|---|---|---|---|---|---|---|---|---|
| total_acc (m/s^2) | 120 | 2642 | 0.0458 | 0.0683 | 0.0788 | 0.0772 | 0.0840 | 0.1310 | 0.1997 | +0.22 |
| body_gyro (rad/s) | 120 | 2642 | 0.0131 | 0.0205 | 0.0264 | 0.0292 | 0.0272 | 0.0256 | 0.0313 | +0.34 |

Ratio of the accelerometer Allan deviation to the white-noise line of the MEMS preset (9.8e-04 (m/s^2)/sqrt(Hz)): 7, 14, 25, 35, 54, 134, 288.

## Reading

* For a still sensor, white noise gives a slope of -0.5. Here the Allan deviation **rises** with tau (slope above zero) and is 7 to about 300 times the MEMS noise line (rising with tau): the signal is the body moving (breathing, small shifts) and the low-pass filters the data set applied, not the sensor's noise. The noise-term fit therefore puts everything into bias instability and rate random walk.
* Conclusion: this public activity data set cannot calibrate the sensor models. That needs a static IMU log of an hour or more, recorded unfiltered on a vibration-isolated table (a task for a person with the hardware).
