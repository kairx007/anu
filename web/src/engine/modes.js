// The mode config, not the code, says which model to load and which channels to read.
export const GESTURE_CLASSES = ['palm', 'fist', 'thumbs_up', 'peace', 'one', 'no_gesture'];

export const MODES = {
  quick: {
    label: 'Pretrained',
    available: true,
    rungs: ['s3'],
    // 288 px: 352 px was too slow on the test phone (ADR-016).
    detector: '/models/quick/small/detector/model.json',
    detectorSmall: null,
    input: 288,
    threshold: 0.65, // the model authors' value; 0.5 gave far more false boxes (ADR-011)
    classChannels: { person: 5 },
    gesture: null,
  },
  full: {
    label: 'Trained',
    available: false, // not deployed: files are kept in web/models-trained (ADR-015)
    rungs: ['s2'], // fp16
    format: 'yolo',
    detector: '/models/full/s2/detector/model.json',
    detectorSmall: null,
    input: 384,
    threshold: 0.4, // to be checked on the validation set
    classes: ['person', 'hand'],
    gesture: '/models/full/s2/gesture/model.json',
  },
};
