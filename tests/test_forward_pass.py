"""
Synthetic forward-pass smoke test for OmicsFusionBRCA.

Purpose: catch dimension-mismatch / GATv2Conv self-loop edge_attr issues
BEFORE running against real preprocessed data. Uses random tensors matching
the documented shapes in models/*.py.
"""
import torch
from torch_geometric.data import Data, Batch

from models.omicsfusion import OmicsFusionBRCA


def make_fake_graph_batch(n_graphs, nodes_per_graph, in_dim, n_edges_per_graph):
    graphs = []
    for _ in range(n_graphs):
        x = torch.randn(nodes_per_graph, in_dim)
        src = torch.randint(0, nodes_per_graph, (n_edges_per_graph,))
        dst = torch.randint(0, nodes_per_graph, (n_edges_per_graph,))
        edge_index = torch.stack([src, dst], dim=0)
        edge_weight = torch.rand(n_edges_per_graph)
        graphs.append(Data(x=x, edge_index=edge_index, edge_weight=edge_weight))
    batch = Batch.from_data_list(graphs)
    return batch


def main():
    torch.manual_seed(0)

    B = 8
    RNA_NODES = 2000
    MIR_NODES = 500
    RNA_IN_DIM = 54
    MIR_IN_DIM = 25
    N_EDGES_RNA = 8000
    N_EDGES_MIR = 1500

    print("Building fake RNA graph batch...")
    rna_batch = make_fake_graph_batch(B, RNA_NODES, RNA_IN_DIM, N_EDGES_RNA)

    print("Building fake miRNA graph batch...")
    mir_batch = make_fake_graph_batch(B, MIR_NODES, MIR_IN_DIM, N_EDGES_MIR)

    meth_x = torch.randn(B, 1000)
    mut_x  = torch.randn(B, 119)
    clin_x = torch.randn(B, 18)

    print("Instantiating OmicsFusionBRCA...")
    model = OmicsFusionBRCA(clin_in_dim=18)
    model.count_parameters()

    print("\n--- Forward pass: TRAIN mode ---")
    model.train()
    logits, attn_weights = model(
        rna_batch.x, rna_batch.edge_index, rna_batch.edge_weight, rna_batch.batch,
        mir_batch.x, mir_batch.edge_index, mir_batch.edge_weight, mir_batch.batch,
        meth_x, mut_x, clin_x,
    )
    print("logits shape:      ", logits.shape, "(expected [B, 5])")
    print("attn_weights shape:", attn_weights.shape, "(expected [B, 4, 6, 6])")
    assert logits.shape == (B, 5), f"BAD logits shape: {logits.shape}"
    assert attn_weights.shape == (B, 4, 6, 6), f"BAD attn shape: {attn_weights.shape}"

    print("\n--- Forward pass: EVAL mode (no modality dropout) ---")
    model.eval()
    with torch.no_grad():
        logits_eval, attn_eval = model(
            rna_batch.x, rna_batch.edge_index, rna_batch.edge_weight, rna_batch.batch,
            mir_batch.x, mir_batch.edge_index, mir_batch.edge_weight, mir_batch.batch,
            meth_x, mut_x, clin_x,
        )
    print("logits shape (eval):", logits_eval.shape)

    print("\n--- get_modality_importance ---")
    importance = model.get_modality_importance(attn_eval)
    print("importance shape:", importance.shape, "(expected [B, 5])")
    print("importance sample[0]:", importance[0].detach().numpy())
    assert importance.shape == (B, 5), f"BAD importance shape: {importance.shape}"

    print("\n--- Backward pass sanity (gradient flow) ---")
    model.train()
    logits, _ = model(
        rna_batch.x, rna_batch.edge_index, rna_batch.edge_weight, rna_batch.batch,
        mir_batch.x, mir_batch.edge_index, mir_batch.edge_weight, mir_batch.batch,
        meth_x, mut_x, clin_x,
    )
    fake_labels = torch.randint(0, 5, (B,))
    loss = torch.nn.functional.cross_entropy(logits, fake_labels)
    loss.backward()

    n_none_grad = 0
    n_zero_grad = 0
    for name, p in model.named_parameters():
        if p.grad is None:
            n_none_grad += 1
            print(f"  [WARN] no gradient reached: {name}")
        elif torch.all(p.grad == 0):
            n_zero_grad += 1
            print(f"  [WARN] all-zero gradient: {name}")

    print(f"\nParameters with NO gradient: {n_none_grad}")
    print(f"Parameters with ALL-ZERO gradient: {n_zero_grad}")

    print("\n--- Self-loop edge_attr behavior check (GATv2Conv footgun) ---")
    enc = model.rna_encoder
    enc.eval()
    with torch.no_grad():
        out_with_weight = enc(rna_batch.x, rna_batch.edge_index,
                               rna_batch.edge_weight, rna_batch.batch)
        out_no_weight = enc(rna_batch.x, rna_batch.edge_index,
                             None, rna_batch.batch)
    diff = (out_with_weight - out_no_weight).abs().max().item()
    print(f"Max abs diff (with vs without edge_weight): {diff:.6f}")
    if diff < 1e-8:
        print("  [WARN] edge_weight appears to have ZERO effect on output -- "
              "check whether GATv2Conv is silently ignoring edge_attr")

    print("\nALL CHECKS PASSED" if (n_none_grad == 0) else
          "\nCOMPLETED WITH WARNINGS -- see above")


if __name__ == "__main__":
    main()
