// Size of the hazard network, read from the exported weights (web/src/data/predictor.json).
import p from "../data/predictor.json";

const first = p.layers[0].W;                       // (hidden, features + age)
export const HIDDEN: number = first.length;
export const FEATURE_COUNT: number = first[0].length - 1;
