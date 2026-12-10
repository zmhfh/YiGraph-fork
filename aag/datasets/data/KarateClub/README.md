# KarateClub benchmark dataset

This directory contains a normalized CSV copy of Zachary's Karate Club network. The source is NetworkX's public `karate_club_graph` dataset, which attributes the network to Wayne W. Zachary's 1977 study of a university karate club.

Sources:

- NetworkX reference: https://networkx.org/documentation/stable/reference/generated/networkx.generators.social.karate_club_graph.html
- Original study: https://doi.org/10.1016/0378-8733(77)90021-7

The graph has 34 nodes and 78 undirected weighted edges. The edge weight is the interaction count provided by the source dataset. Expected answers for deterministic regression questions are in [benchmark_questions.yaml](benchmark_questions.yaml). The expected values were independently calculated with NetworkX 3.5.

The files are stored as a test fixture so graph algorithms can be checked without an LLM, database, network, or embedding model.
