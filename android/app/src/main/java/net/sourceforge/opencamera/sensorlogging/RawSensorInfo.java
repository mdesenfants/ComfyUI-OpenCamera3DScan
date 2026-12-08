package net.sourceforge.opencamera.sensorlogging;

import android.content.Context;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.util.Log;

import net.sourceforge.opencamera.MainActivity;
import net.sourceforge.opencamera.MyDebug;
import net.sourceforge.opencamera.StorageUtils;
import net.sourceforge.opencamera.StorageUtilsWrapper;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.Arrays;
import java.util.Collections;
import java.util.Date;
import java.util.HashMap;
import java.util.List;
import java.util.Map;


/**
 * Handles gyroscope and accelerometer raw info recording
 * Assumes all the used sensor types are motion or position sensors
 * and output [x, y, z] values -- the class should be updated if that changes
 */
public class RawSensorInfo implements SensorEventListener {
    private static final String TAG = "RawSensorInfo";
    private static final String CSV_SEPARATOR = ",";
    private static final List<Integer> SENSOR_TYPES = Collections.unmodifiableList(
            Arrays.asList(Sensor.TYPE_ACCELEROMETER, Sensor.TYPE_GYROSCOPE, Sensor.TYPE_MAGNETIC_FIELD)
    );
    private static final Map<Integer, String> SENSOR_TYPE_NAMES;
    static {
        SENSOR_TYPE_NAMES = new HashMap<>();
        SENSOR_TYPE_NAMES.put(Sensor.TYPE_ACCELEROMETER, "accel");
        SENSOR_TYPE_NAMES.put(Sensor.TYPE_GYROSCOPE, "gyro");
        SENSOR_TYPE_NAMES.put(Sensor.TYPE_MAGNETIC_FIELD, "magnetic");
    }

    final private SensorManager mSensorManager;
/*    final private Sensor mSensorGyro;
    final private Sensor mSensorAccel;
    final private Sensor mSensorMagnetic;
    private PrintWriter mGyroBufferedWriter;
    private PrintWriter mAccelBufferedWriter;*/
    private volatile boolean mIsRecording;
    private final Map<Integer, Sensor> mUsedSensorMap;
    private final Map<Integer, PrintWriter> mSensorWriterMap;
    private final Map<Integer, File> mLastSensorFilesMap;
    // OpenCamera3D: per-recording registration/writer status, guarded by "this".
    private final Map<Integer, Boolean> mRegisteredMap = new HashMap<>();
    private final Map<Integer, Integer> mRequestedPeriodMap = new HashMap<>();
    private final Map<Integer, Boolean> mWriterFailedMap = new HashMap<>();

    /** @return an immutable copy of the files written by the last recording. */
    public synchronized Map<Integer, File> getLastSensorFilesMap() {
        return Collections.unmodifiableMap(new HashMap<>(mLastSensorFilesMap));
    }

    /** Immutable descriptor of a sensor for the capture manifest, frozen at stop time. */
    public synchronized CaptureSessionSnapshot.SensorDescriptor describeSensor(int sensorType, boolean enabled) {
        Sensor sensor = mUsedSensorMap.get(sensorType);
        if (sensor == null) return CaptureSessionSnapshot.SensorDescriptor.unavailable();
        int minDelayUs = sensor.getMinDelay();
        Boolean registered = mRegisteredMap.get(sensorType);
        Boolean writerFailed = mWriterFailedMap.get(sensorType);
        Integer requested = mRequestedPeriodMap.get(sensorType);
        return new CaptureSessionSnapshot.SensorDescriptor(true, enabled,
                registered != null && registered, writerFailed != null && writerFailed,
                sensor.getName(), sensor.getVendor(),
                minDelayUs > 0 ? 1e6 / minDelayUs : 0.0,
                requested == null ? -1 : requested);
    }

    public boolean isSensorAvailable(int sensorType) {
        return mUsedSensorMap.get(sensorType) != null;
    }

    public RawSensorInfo(MainActivity context) {
        mSensorManager = (SensorManager) context.getSystemService(Context.SENSOR_SERVICE);
        mUsedSensorMap = new HashMap<>();
        mSensorWriterMap = new HashMap<>();
        mLastSensorFilesMap = new HashMap<>();

        for (Integer sensorType : SENSOR_TYPES) {
            mUsedSensorMap.put(sensorType, mSensorManager.getDefaultSensor(sensorType));
        }
/*      mSensorGyro = mSensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
        mSensorAccel = mSensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        mContext = context;
        mSensorMagnetic = mSensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD);

        if (MyDebug.LOG) {
            Log.d(TAG, "RawSensorInfo");
            if (mSensorGyro == null) {
                Log.d(TAG, "Gyroscope not available");
            }
            if (mSensorAccel == null) {
                Log.d(TAG, "Accelerometer not available");
            }
        }*/
    }

    public int getSensorMinDelay(int sensorType) {
        Sensor sensor = mUsedSensorMap.get(sensorType);
        if (sensor != null) {
            return sensor.getMinDelay();
        } else {
            // Unsupported sensorType
            if (MyDebug.LOG) {
                Log.d(TAG, "Unsupported sensor type was provided");
            }
            return 0;
        }
    }

    @Override
    public synchronized void onSensorChanged(SensorEvent event) {
        if (mIsRecording) {
            StringBuilder sensorData = new StringBuilder();
            for (int j = 0; j < 3; j++) {
                sensorData.append(event.values[j]).append(CSV_SEPARATOR);
            }
            sensorData.append(event.timestamp).append("\n");

            Sensor sensor = mUsedSensorMap.get(event.sensor.getType());
            if (sensor != null) {
                PrintWriter sensorWriter = mSensorWriterMap.get(event.sensor.getType());
                if (sensorWriter != null) {
                    sensorWriter.write(sensorData.toString());
                } else {
                    if (MyDebug.LOG) {
                        Log.d(TAG, "Sensor writer for the requested type wasn't initialized");
                    }
                }
            }
            /*if (event.sensor.getType() == Sensor.TYPE_ACCELEROMETER && mAccelBufferedWriter != null) {
                mAccelBufferedWriter.write(sensorData.toString());
            } else if (event.sensor.getType() == Sensor.TYPE_GYROSCOPE && mGyroBufferedWriter != null) {
                mGyroBufferedWriter.write(sensorData.toString());
            }*/
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {
        // TODO: Add logs for when sensor accuracy decreased
    }

    /**
     * Handles sensor info file creation, uses StorageUtils to work both with SAF and standard file
     * access.
     */
    private FileWriter getRawSensorInfoFileWriter(MainActivity mainActivity, Integer sensorType, String sensorName,
                                                  Date lastVideoDate) throws IOException {
        StorageUtilsWrapper storageUtils = mainActivity.getStorageUtils();
        FileWriter fileWriter;
        try {
            if (storageUtils.isUsingSAF()) {
                Uri saveUri = storageUtils.createOutputCaptureInfoFileSAF(
                        StorageUtils.MEDIA_TYPE_RAW_SENSOR_INFO, sensorName, "csv", lastVideoDate
                );
                ParcelFileDescriptor rawSensorInfoPfd = mainActivity
                        .getContentResolver()
                        .openFileDescriptor(saveUri, "w");
                if (rawSensorInfoPfd != null) {
                    fileWriter = new FileWriter(rawSensorInfoPfd.getFileDescriptor());
                    File saveFile = storageUtils.getFileFromDocumentUriSAF(saveUri, false);
                    storageUtils.broadcastFile(saveFile, true, false, true);
                    mLastSensorFilesMap.put(sensorType, saveFile);
                } else {
                    throw new IOException("File descriptor was null");
                }
            } else {
                File saveFile = storageUtils.createOutputCaptureInfoFile(
                        StorageUtils.MEDIA_TYPE_RAW_SENSOR_INFO, sensorName, "csv", lastVideoDate
                );
                fileWriter = new FileWriter(saveFile);
                if (MyDebug.LOG) {
                    Log.d(TAG, "save to: " + saveFile.getAbsolutePath());
                }
                mLastSensorFilesMap.put(sensorType, saveFile);
                storageUtils.broadcastFile(saveFile, false, false, false);
            }
            return fileWriter;
        } catch (IOException e) {
            e.printStackTrace();
            if (MyDebug.LOG) {
                Log.e(TAG, "failed to open raw sensor info files");
            }
            throw new IOException(e);
        }
    }

    private PrintWriter setupRawSensorInfoWriter(MainActivity mainActivity, Integer sensorType, String sensorName,
            Date currentVideoDate) throws IOException {
        FileWriter rawSensorInfoFileWriter = getRawSensorInfoFileWriter(
                mainActivity, sensorType, sensorName, currentVideoDate
        );
        PrintWriter rawSensorInfoWriter = new PrintWriter(
                new BufferedWriter(rawSensorInfoFileWriter)
        );
        return rawSensorInfoWriter;
    }

    public void startRecording(MainActivity mainActivity, Date currentVideoDate) {
        Map<Integer, Boolean> wantSensorRecordingMap = new HashMap<>();
        for (Integer sensorType : SENSOR_TYPES) {
            wantSensorRecordingMap.put(sensorType, true);
        }
        startRecording(mainActivity, currentVideoDate, wantSensorRecordingMap);
    }

    public synchronized void startRecording(MainActivity mainActivity, Date currentVideoDate, Map<Integer, Boolean> wantSensorRecordingMap) {
        mLastSensorFilesMap.clear();
        mWriterFailedMap.clear();
        boolean anyWriter = false;
        {
/*            if (wantGyroRecording && mSensorGyro != null) {
                mGyroBufferedWriter = setupRawSensorInfoWriter(
                        mainActivity, SENSOR_TYPE_GYRO, currentVideoDate
                );
            }
            if (wantAccelRecording && mSensorAccel != null) {
                mAccelBufferedWriter = setupRawSensorInfoWriter(
                        mainActivity, SENSOR_TYPE_ACCEL, currentVideoDate
                );
            }*/
            for (Integer sensorType : wantSensorRecordingMap.keySet()) {
                Boolean wantRecording = wantSensorRecordingMap.get(sensorType);
                if (sensorType != null &&
                        wantRecording != null &&
                        wantRecording == true
                ) {
                    try {
                        mSensorWriterMap.put(
                                sensorType,
                                setupRawSensorInfoWriter(mainActivity, sensorType, SENSOR_TYPE_NAMES.get(sensorType), currentVideoDate)
                        );
                        anyWriter = true;
                    } catch (IOException e) {
                        // OpenCamera3D: record the failure per sensor instead of silently dropping it.
                        mWriterFailedMap.put(sensorType, true);
                        mLastSensorFilesMap.remove(sensorType);
                        Log.e(TAG, "Unable to setup sensor info writer for " + sensorType, e);
                    }
                }
            }
            mIsRecording = anyWriter;
        }
    }

    public synchronized void stopRecording() {
        if (MyDebug.LOG) {
            Log.d(TAG, "Close all files");
        }
        mIsRecording = false;
        for (Map.Entry<Integer, PrintWriter> entry : mSensorWriterMap.entrySet()) {
            PrintWriter sensorWriter = entry.getValue();
            if (sensorWriter != null) {
                // checkError() flushes; PrintWriter swallows IOExceptions otherwise.
                if (sensorWriter.checkError()) mWriterFailedMap.put(entry.getKey(), true);
                sensorWriter.close();
            }
        }
        /*if (mGyroBufferedWriter != null) {
            mGyroBufferedWriter.flush();
            mGyroBufferedWriter.close();
        }
        if (mAccelBufferedWriter != null) {
            mAccelBufferedWriter.flush();
            mAccelBufferedWriter.close();
        }*/
        mSensorWriterMap.clear();
    }

    public boolean isRecording() {
        return mIsRecording;
    }

    public void enableSensors(Map<Integer, Integer> sampleRateMap) {
        if (MyDebug.LOG) {
            Log.d(TAG, "enableSensors");
        }
        for (Integer sensorType : mUsedSensorMap.keySet()) {
            Integer sampleRate = sampleRateMap.get(sensorType);
            if (sampleRate == null) {
                // Assign default value if not provided
                sampleRate = 0;
            }

            if (sensorType != null) {
                enableSensor(sensorType, sampleRate);
            }

        }
        /*enableSensor(Sensor.TYPE_GYROSCOPE, gyroSampleRate);
        enableSensor(Sensor.TYPE_ACCELEROMETER, accelSampleRate);*/
    }


    /**
     * Enables sensor with specified frequency
     * @return Returns false if sensor isn't available
     */
    public boolean enableSensor(int sensorType, int sampleRate) {
        if (MyDebug.LOG) {
            Log.d(TAG, "enableSensor");
        }

        Sensor sensor = mUsedSensorMap.get(sensorType);
        if (sensor != null) {
            boolean registered = mSensorManager.registerListener(this, sensor, sampleRate);
            synchronized (this) {
                mRegisteredMap.put(sensorType, registered);
                mRequestedPeriodMap.put(sensorType, sampleRate);
            }
            return registered;
        } else {
            synchronized (this) {
                mRegisteredMap.put(sensorType, false);
            }
            return false;
        }
        /*if (sensorType == Sensor.TYPE_ACCELEROMETER) {
            if (mSensorAccel == null) return false;
            mSensorManager.registerListener(this, mSensorAccel, sampleRate);
            return true;
        } else if (sensorType == Sensor.TYPE_GYROSCOPE) {
            if (mSensorGyro == null) return false;
            mSensorManager.registerListener(this, mSensorGyro, sampleRate);
            return true;
        } else {
            return false;
        }*/
    }

    public void disableSensors() {
        if (MyDebug.LOG) {
            Log.d(TAG, "disableSensors");
        }
        mSensorManager.unregisterListener(this);
        synchronized (this) {
            mRegisteredMap.clear();
            mRequestedPeriodMap.clear();
        }
    }
}
