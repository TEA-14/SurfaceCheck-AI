import examples from "../../ml/artifacts/examples.json";

// Preserve the original dataset label even when the model is wrong.
export const examplesByIndex = examples.map(({ path, outcome }) => ({
  hasCrack: path.startsWith("raw/Positive/"),
  outcome,
}));
