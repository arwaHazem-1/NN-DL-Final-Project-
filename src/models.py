"""Models: the paper's six compact CNNs, the MLP baseline, and our improved CNN (bonus).

The paper's layers are copied from the authors' own code
(github.com/adanantonio07A/MalariaClassification_JetsonTX2, CNNMalariaCellMultiArchs.py):

    Conv2D(F, 3x3, relu) -> MaxPool(2x2)
    Conv2D(F, 3x3, relu) -> MaxPool(2x2)
    [Conv2D(F, 3x3, relu) -> MaxPool(2x2)]     only in the 3-conv variants
    Flatten -> Dense(F, relu) -> output

    Arch1: F=32, 2 conv   Arch2: F=32, 3 conv
    Arch3: F=48, 2 conv   Arch4: F=48, 3 conv
    Arch5: F=64, 2 conv   Arch6: F=64, 3 conv   <- the paper's best (97.72%), our main model

The ONLY change for our dataset is the output layer: the paper has 2 classes
(1 sigmoid unit + binary cross-entropy); brain MRI has 4 classes
(4 softmax units + categorical cross-entropy). With 2 classes we keep the paper's exact head.

Line-by-line reading guide: explanations/focus/01_paper_cnn_in_models_py.md
"""
import tensorflow as tf
from tensorflow.keras import layers, models

# (filters F, number of Conv+Pool blocks). The paper names a net by repeating F,
# so arch6 (64, 3) is the paper's "64x64x64".
PAPER_ARCHS = {
    "arch1": (32, 2), "arch2": (32, 3),
    "arch3": (48, 2), "arch4": (48, 3),
    "arch5": (64, 2), "arch6": (64, 3),
}


def output_head(num_classes):
    """Paper head for binary problems, softmax head for multi-class problems.

    2 classes (malaria): one neuron + sigmoid. Output is P(parasitized).
    The loss paired with this in build_model is binary_crossentropy, and
    evaluate.probs_to_labels thresholds at 0.5.

    Any other count (brain = 4, Arabic = 28): one neuron per class + softmax,
    so the outputs are positive and sum to 1. The paired loss is
    sparse_categorical_crossentropy (integer labels, not one-hot).
    """
    if num_classes == 2:
        return layers.Dense(1, activation="sigmoid", name="output")
    return layers.Dense(num_classes, activation="softmax", name="output")


def paper_cnn(arch, input_shape, num_classes):
    """One of the paper's six compact CNNs (same layers, same order, same sizes).

    arch: "arch1" .. "arch6".
    input_shape: (64, 64, 1) in this project (grayscale, no batch dimension).
    num_classes: 4 brain, 2 malaria, 28 Arabic. Only the last layer uses this.

    Arch6 forward shapes (valid 3x3 conv drops 2 px; 2x2 pool halves and floors):
        64x64x1
        conv1 62x62x64  (params 3*3*1*64+64 = 640)
        pool1 31x31x64
        conv2 29x29x64  (params 3*3*64*64+64 = 36928)
        pool2 14x14x64  (29//2 = 14, the odd row/column is dropped)
        conv3 12x12x64  (params 36928)
        pool3 6x6x64
        flatten 2304    (6*6*64)
        dense 64        (params 2304*64+64 = 147520)
        softmax 4       (params 64*4+4 = 260)
        total 222276
    Malaria's sigmoid head has 65 params instead of 260, so that total is 222081.
    No augmentation, BatchNorm, Dropout, or "same" padding: those are not in the paper.
    """
    filters, n_conv = PAPER_ARCHS[arch]
    # Sequential = one stack, no skip connections. The name shows up in summary().
    m = models.Sequential(name=arch)
    # Declares (H, W, C). The batch size is not part of input_shape.
    m.add(layers.Input(shape=input_shape))
    for i in range(n_conv):
        # activation="relu" is max(0, conv(x)+bias). Default padding "valid", stride 1.
        # Bias is on. Every block uses the same F, as in the paper.
        m.add(layers.Conv2D(filters, (3, 3), activation="relu", name=f"conv{i+1}"))
        # Stride defaults to the pool size, so this is stride 2. No learned weights.
        m.add(layers.MaxPool2D(pool_size=(2, 2), name=f"pool{i+1}"))
    # (H, W, F) -> a vector of length H*W*F so Dense can read it.
    m.add(layers.Flatten(name="flatten"))
    # The paper's code uses ONE Dense(F), not the extra Dense(128) mentioned in the text.
    m.add(layers.Dense(filters, activation="relu", name="dense"))
    m.add(output_head(num_classes))
    return m


def mlp_baseline(input_shape, num_classes):
    """Simple course baseline (ANN): a fully connected network on the raw pixels.

    64*64*1 = 4096 inputs -> Dense 256 -> Dense 128 -> the same head as the CNN.
    Parameter count on brain MRI: 4096*256+256 + 256*128+128 + 128*4+4 = 1082244.
    Same loss, Adam lr, batch, epochs, and split as paper_cnn, so the comparison is fair.
    It has no convolution, so it cannot share a local 3x3 pattern across the image.
    """
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Flatten(name="flatten"),                     # 64*64*1 = 4096 inputs
        layers.Dense(256, activation="relu", name="dense1"),
        layers.Dense(128, activation="relu", name="dense2"),
        output_head(num_classes),
    ], name="mlp_baseline")


def improved_cnn(input_shape, num_classes, batchnorm=True, dropout=0.5, augment=True, flip=True):
    """Bonus: Arch6 + three small changes (each can be switched off for the ablation).

    - augment:   random flips / small rotations / zooms, ONLY during training
                 (more variety from 4.8k training images -> less overfitting).
                 Keras applies these when training=True and skips them in predict/validation.
                 RandomRotation(0.05) is a fraction of a full turn: 0.05*360 = +-18 degrees.
                 RandomZoom(0.1) is +-10%. Shape stays 64x64x1, so later layers match Arch6.
    - batchnorm: BatchNormalization after every convolution (stabler, faster training)
    - dropout:   Dropout before and after the Dense layer (regularisation)
    - flip=False: no mirror images. Used for handwritten characters, where a
                 mirrored letter can become a different letter.
    The convolution/pooling/dense sizes are exactly Arch6's.

    Validation on brain MRI (seed 42) selected augmentation only. BatchNorm and
    dropout scored worse, so the diagram and the final bonus runs use arch6_aug:
    batchnorm=False, dropout=0.0. Then use_bias stays True and there is no Dropout
    layer, and the parameter count stays 222276. ReLU is a separate Activation so
    BatchNorm can sit between conv and ReLU when it is switched on; with BatchNorm
    off, Conv + Activation("relu") is the same function as Conv(activation="relu").
    """
    m = models.Sequential(name="arch6_improved")
    m.add(layers.Input(shape=input_shape))
    if augment:
        if flip:
            m.add(layers.RandomFlip("horizontal", name="aug_flip"))
        m.add(layers.RandomRotation(0.05, name="aug_rotate"))   # +-18 degrees
        m.add(layers.RandomZoom(0.1, name="aug_zoom"))
    for i in range(3):
        # use_bias=False only when BatchNorm follows: BN already learns a shift.
        m.add(layers.Conv2D(64, (3, 3), use_bias=not batchnorm, name=f"conv{i+1}"))
        if batchnorm:
            m.add(layers.BatchNormalization(name=f"bn{i+1}"))
        m.add(layers.Activation("relu", name=f"relu{i+1}"))
        m.add(layers.MaxPool2D(pool_size=(2, 2), name=f"pool{i+1}"))
    m.add(layers.Flatten(name="flatten"))
    if dropout:
        m.add(layers.Dropout(dropout, name="drop1"))
    m.add(layers.Dense(64, activation="relu", name="dense"))
    if dropout:
        # Second dropout is half the first rate (default 0.5 -> 0.25).
        m.add(layers.Dropout(dropout / 2, name="drop2"))
    m.add(output_head(num_classes))
    return m


# name -> builder(input_shape, num_classes). Used by train.py --model <name>.
# a=a binds the loop variable now. Without it every lambda would build arch6,
# because a would be read later, after the loop has finished.
MODEL_BUILDERS = {a: (lambda s, n, a=a: paper_cnn(a, s, n)) for a in PAPER_ARCHS}
MODEL_BUILDERS.update({
    "mlp": mlp_baseline,
    "improved": improved_cnn,                                                      # all three changes
    "improved_noaug": lambda s, n: improved_cnn(s, n, augment=False),              # ablation
    "improved_nobn": lambda s, n: improved_cnn(s, n, batchnorm=False),             # ablation
    "improved_nodrop": lambda s, n: improved_cnn(s, n, dropout=0.0),               # ablation
    "arch6_aug": lambda s, n: improved_cnn(s, n, batchnorm=False, dropout=0.0),    # augmentation only
    # augmentation without flips, for the Arabic characters (mirroring changes letters)
    "arch6_aug_noflip": lambda s, n: improved_cnn(s, n, batchnorm=False, dropout=0.0, flip=False),
})


def build_model(name, input_shape, num_classes, learning_rate=1e-3):
    """Build and compile: Adam(lr=0.001) like the paper; loss depends on #classes.

    paper_cnn does not compile. fit() would fail without this step.
    Metric "accuracy" is what history.csv and the curves plot later.
    """
    model = MODEL_BUILDERS[name](input_shape, num_classes)
    loss = "binary_crossentropy" if num_classes == 2 else "sparse_categorical_crossentropy"
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=loss, metrics=["accuracy"])
    return model
