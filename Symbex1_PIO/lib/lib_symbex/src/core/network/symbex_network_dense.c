/* SPDX-License-Identifier: AGPL-3.0-or-later
 * Copyright (C) 2026 Carlos Duarte and SYMBEX-1 contributors */
/*
 * symbex_network_dense.c -- implementation. Chains dense/gated layers,
 * packing raw dense scores between layers (gated already packs internally).
 * The last layer uses direct argmax, without packing -- it's the final
 * classification decision.
 */

#include <stddef.h>
#include "core/network/symbex_network_dense.h"
#include "layers/dense/symbex_dense.h"
#include "layers/dense/symbex_gated.h"
#include "ops/symbex_bitpack.h"

void symbex_network_dense_init(struct SymbexNetworkDense* net) {
    net->layer_count = 0;
}

bool symbex_network_dense_add_dense(struct SymbexNetworkDense* net, const struct SymbexLayerData* layer) {
    if (net->layer_count >= SYMBEX_NETWORK_DENSE_MAX_LAYERS) return false;
    struct SymbexNetworkDenseLayer* slot = &net->layers[net->layer_count++];
    slot->type = SYMBEX_DENSE_LAYER_DENSE;
    slot->dense = layer;
    slot->gated = NULL;
    slot->k_active = 0;
    return true;
}

bool symbex_network_dense_add_gated(struct SymbexNetworkDense* net, const struct SymbexGatedLayerData* layer, uint16_t k_active) {
    if (net->layer_count >= SYMBEX_NETWORK_DENSE_MAX_LAYERS) return false;
    struct SymbexNetworkDenseLayer* slot = &net->layers[net->layer_count++];
    slot->type = SYMBEX_DENSE_LAYER_GATED;
    slot->dense = NULL;
    slot->gated = layer;
    slot->k_active = k_active;
    return true;
}

int symbex_network_dense_run(
    const struct SymbexNetworkDense* net,
    const uint32_t* input_planes,
    uint32_t* buffer_a, uint32_t* buffer_b,
    int32_t* scores_buffer, bool* active_blocks_buffer
) {
    if (net->layer_count == 0) return 0;

    const uint32_t* current_input = input_planes;
    uint32_t* current_output = buffer_a;

    for (int i = 0; i < net->layer_count; i++) {
        const struct SymbexNetworkDenseLayer* layer = &net->layers[i];
        bool is_last = (i == net->layer_count - 1);

        if (layer->type == SYMBEX_DENSE_LAYER_DENSE) {
            if (is_last) {
                return symbex_dense_argmax(current_input, layer->dense);
            }
            symbex_dense_forward(current_input, scores_buffer, layer->dense);
            symbex_bitpack_from_scores(scores_buffer, current_output, layer->dense->out_features);
        } else {
            symbex_gated_evaluate(current_input, active_blocks_buffer, layer->gated, layer->k_active);
            if (is_last) {
                return symbex_gated_argmax(current_input, active_blocks_buffer, layer->gated);
            }
            symbex_gated_forward(current_input, current_output, active_blocks_buffer, layer->gated);
        }

        // Ping-pong between intermediate layers
        current_input = current_output;
        current_output = (current_output == buffer_a) ? buffer_b : buffer_a;
    }

    return 0; // Should not reach here -- the last layer always returns above
}
