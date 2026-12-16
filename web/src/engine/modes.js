// The mode config, not the code, says which model to load and which channels to read.
export const GESTURE_CLASSES = ['palm', 'fist', 'thumbs_up', 'peace', 'one', 'no_gesture'];

export const MODES = {
  quick: {
    label: 'Quick',
    available: true,
    rungs: ['s1', 's2', 's3'],
    detector: '/models/quick/s3/detector/model.json',
    detectorSmall: null, // 288 px graph, not exported yet
    input: 352,
    threshold: 0.65, // the model authors' value; 0.5 gave far more false boxes (ADR-011)
    classChannels: { person: 5 },
    gesture: null,
  },
  full: {
    label: 'Full',
    available: false, // models not trained yet
    rungs: ['s3'],
    detector: '/models/full/s3/detector/model.json',
    detectorSmall: null,
    input: 352,
    threshold: 0.5, // to be chosen on the validation set once trained
    classChannels: { person: 5, hand: 6 },
    gesture: '/models/full/s3/gesture/model.json',
  },
};
