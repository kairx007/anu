// The mode config, not the code, says which model to load and which channels to read.
export const GESTURE_CLASSES = ['palm', 'fist', 'thumbs_up', 'peace', 'one', 'no_gesture'];

export const MODES = {
  quick: {
    label: 'Pretrained',
    available: true,
    rungs: ['s1', 's2', 's3'],
    detector: '/models/quick/s3/detector/model.json',
    detectorSmall: '/models/quick/small/detector/model.json', // 288 px
    input: 352,
    threshold: 0.65, // the model authors' value; 0.5 gave far more false boxes (ADR-011)
    classChannels: { person: 5 },
    gesture: null,
  },
  full: {
    label: 'Trained',
    available: false, // switch on once the exported models are in public/models/full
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
