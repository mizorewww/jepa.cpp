# JEPA inference in C++

A world model predicts how an observation changes under an action. In jepa.cpp the prediction
is a vector. A planner can compare hundreds of possible futures without rendering a single image.

## One decision in Toy Square

Suppose a white square moves across a black image. We observe three frames and want it to reach
the position shown in a fourth frame. The encoder gives us three states and a goal. Keep the
actions already taken separate from the actions under consideration.

| Prediction | Input pairs in a three-frame window | Output |
| --- | --- | --- |
| First | (z0, a0), (z1, a1), (z2, u0) | z3 |
| Second | (z1, a1), (z2, u0), (z3, u1) | z4 |
| Third | (z2, u0), (z3, u1), (z4, u2) | z5 |

Here a0 and a1 are observed. Each candidate supplies its own u0, u1 and u2. When the window
slides, the oldest pair leaves and position indices start at zero again.

For LeWM, the score is the squared distance between the final state and the goal. For a goal of (1, 1),
two predictions (1, 2) and (3, 5) score 1 and 20. The lower score wins. After executing the
first action, observe the world again and repeat the decision with the new history.

## Inference contract

The model owns the weights. Each context holds working memory for one synchronous call at a time.
The application owns input and output buffers, the frame history and the past actions. Pass
contiguous row-major float32 values normalized exactly as in training.

| Operation | Inputs | Output |
| --- | --- | --- |
| Encode | T RGB frames in channel-first order | T states of width D |
| Roll out | H states and H−1+K actions | H initial and K predicted states |
| Score | H states, H−1 past actions, S sequences of K future actions, one goal | S costs in input order |

Check the [model-specific input and scoring conventions](models.md).
Read the [performance protocol](performance.md) before comparing devices or precision formats.
