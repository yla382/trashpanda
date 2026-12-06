"""What the wrappers for diffusers pipelines and for transformers models have in common: building a model without its weights
(`meta`), making a placeholder say its dtype and device (`shim`), finding the weight files of a folder (`weights`) and the
folder of a repo of the Hugging Face Hub (`hub`), and pairing the names in a weight file with the names of a model (`names`,
with the rules of transformers in `from_transformers`). It imports no model library until one is needed."""
