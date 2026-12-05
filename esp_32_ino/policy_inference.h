
#pragma once

#include <math.h>
#include "policy_weights.h"

float runSACPolicy(const float obs[3]) {

    float a[POLICY_MAX_NEURONS] = {0};
    float b[POLICY_MAX_NEURONS] = {0};

    for (int i = 0; i < 3; i++) {
        a[i] = obs[i];
    }

    for (int layer = 0;
         layer < POLICY_NUM_LAYERS;
         layer++) {

        int inputs = POLICY_DIMS[layer];
        int outputs = POLICY_DIMS[layer + 1];

        for (int o = 0; o < outputs; o++) {

            float sum = POLICY_B[layer][o];

            for (int i = 0; i < inputs; i++) {

                sum +=
                    POLICY_W[layer][o * inputs + i] * a[i];
            }

            // ReLU hidden layers
            if (layer < POLICY_NUM_LAYERS - 1) {
                b[o] = fmaxf(0.0f, sum);
            }
            else {
                // SAC deterministic squashed action
                b[o] = tanhf(sum);
            }
        }

        for (int i = 0; i < outputs; i++) {
            a[i] = b[i];
        }
    }

    return a[0];
}
