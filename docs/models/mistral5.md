# Mistral 5 Nano

Use [Mistral-5-Nano-Preview-MXFP4.basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/tree/main)
directly as the model file. The engine detects its block layout on load. No checkpoint conversion or second pack is needed.

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

For an existing server entry, change the model path and keep its alias. Use `--vision dynamic` on the server for
the embedded image encoder. The pack includes the MTP weights used by `--spec 2` and higher.

The engine separates scales from the packed MXFP8 projections and rearranges the MXFP4 expert codes in memory
once at load. The published pack stores the recurrent projections and output head as MXFP8. The earlier local
pack stores those matrices in BF16, so generated tokens can differ between the two. Both layouts remain readable.
