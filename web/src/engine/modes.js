// The mode config, not the code, says which model to load and which channels to read.
export const GESTURE_CLASSES = ['palm', 'fist', 'thumbs_up', 'peace', 'one', 'no_gesture'];

export const MODES = {
  tiny: {
    label: 'Ours',
    available: true,
    rungs: ['s3'],
    // Our two-class detector and gesture model. ?input=288 loads the larger detector.
    detector: '/models/tiny/s3/detector/model.json',
    detectorSmall: null,
    input: 256,
    threshold: 0.5, // provisional: not yet chosen on validation images
    classChannels: { person: 5, hand: 6 },
    minScore: { person: 0.8, hand: 0.8 }, // stricter than threshold, asked for to cut false boxes
    gesture: '/models/tiny/s3/gesture/model.json',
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
