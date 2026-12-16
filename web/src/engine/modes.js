// The mode config, not the code, says which model to load and which channels to read.
export const GESTURE_CLASSES = ['palm', 'fist', 'thumbs_up', 'peace', 'one', 'no_gesture'];

export const MODES = {
  quick: {
    label: 'Quick (person)',
    detector: '/models/quick/s3/detector/model.json',
    detectorSmall: null, // 288 px graph, not exported yet
    input: 352,
    classChannels: { person: 5 },
    gesture: null,
  },
  full: {
    label: 'Full (person, hand, gesture)',
    detector: '/models/full/s3/detector/model.json',
    detectorSmall: null,
    input: 352,
    classChannels: { person: 5, hand: 6 },
    gesture: '/models/full/s3/gesture/model.json',
  },
};
