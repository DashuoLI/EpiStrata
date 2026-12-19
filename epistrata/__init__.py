"""EpiStrata: methylation prediction from personal sequence.

Two stages, one package each:

    epistrata.base_model   bin-level model (128 bp bins, 9 chromatin marks + methylation)
    epistrata.cpg_model    single-CpG model on top of the frozen base

The sequence backbone is EpiGePT (Zeng lab, https://github.com/ZjGaothu/EpiGePT); cite it
alongside this repository.
"""
