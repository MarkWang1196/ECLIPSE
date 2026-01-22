# ECLIPSE: Encrypted Speculative Decoding for Private LLM Inference

This repository contains a reference implementation of **ECLIPSE**, an edge–cloud collaborative private inference framework based on speculative decoding and fully homomorphic encryption.

## Overview

The implementation is built on top of the **DESILO FHE** library and demonstrates the core components of the ECLIPSE framework, including:
- Encryption-friendly speculative verification
- Approximate KL-divergence computation under FHE
- Edge–cloud collaborative inference workflow

This code is intended for research and experimental evaluation purposes.

## Requirements

The implementation relies on the DESILO FHE library and standard Python dependencies.

To install the required packages, run:
```bash
pip install -r requirements.txt
```
## Running the Demo

After installing the dependencies, you can run the inference script with:

```bash
python infer.py
```

This command executes the encrypted speculative inference workflow using the DESILO FHE backend.

## Experimental Details

The current release provides a minimal runnable example that reflects the experimental design described in the paper.  
Additional implementation details, parameter configurations, optimization strategies, and full experimental settings will be released together with the final version of the paper.

## Notes

- This code is intended for academic research purposes only.
- The implementation focuses on validating the feasibility and efficiency of speculative decoding under homomorphic encryption.
- Further system-level optimizations and extended benchmarks are omitted in this version.

## License

This project is released for research use only.