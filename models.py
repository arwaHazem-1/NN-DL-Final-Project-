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
"""
import tensorflow as tf
from tensorflow.keras import layers, models

PAPER_ARCHS = {
    "arch1": (32, 2), "arch2": (32, 3),
    "arch3": (48, 2), "arch4": (48, 3),
    "arch5": (64, 2), "arch6": (64, 3),
}


def output_head(num_classes):
    """Paper head for binary problems, softmax head for multi-class problems."""
    if num_classes == 2:
        return layers.Dense(1, activation="sigmoid", name="output")
    return layers.Dense(num_classes, activation="softmax", name="output")


def paper_cnn(arch, input_shape, num_classes):
    """One of the paper's six compact CNNs (same layers, same order, same sizes)."""
    filters, n_conv = PAPER_ARCHS[arch]
    m = models.Sequential(name=arch)
    m.add(layers.Input(shape=input_shape))
    for i in range(n_conv):
        m.add(layers.Conv2D(filters, (3, 3), activation="relu", name=f"conv{i+1}"))
        m.add(layers.MaxPool2D(pool_size=(2, 2), name=f"pool{i+1}"))
    m.add(layers.Flatten(name="flatten"))
    m.add(layers.Dense(filters, activation="relu", name="dense"))
    m.add(output_head(num_classes))
    return m


def mlp_baseline(input_shape, num_classes):
    """Simple course baseline (ANN): a fully connected network on the raw pixels."""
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
                 (more variety from 4.8k training images -> less overfitting)
    - batchnorm: BatchNormalization after every convolution (stabler, faster training)
    - dropout:   Dropout before and after the Dense layer (regularisation)
    - flip=False: no mirror images. Used for handwritten characters, where a
                 mirrored letter can become a different letter.
    The convolution/pooling/dense sizes are exactly Arch6's.
    """
    m = models.Sequential(name="arch6_improved")
    m.add(layers.Input(shape=input_shape))
    if augment:
        if flip:
            m.add(layers.RandomFlip("horizontal", name="aug_flip"))
        m.add(layers.RandomRotation(0.05, name="aug_rotate"))   # +-18 degrees
        m.add(layers.RandomZoom(0.1, name="aug_zoom"))
    for i in range(3):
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
        m.add(layers.Dropout(dropout / 2, name="drop2"))
    m.add(output_head(num_classes))
    return m


# name -> builder(input_shape, num_classes). Used by train.py --model <name>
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
    """Build and compile: Adam(lr=0.001) like the paper; loss depends on #classes."""
    model = MODEL_BUILDERS[name](input_shape, num_classes)
    loss = "binary_crossentropy" if num_classes == 2 else "sparse_categorical_crossentropy"
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=loss, metrics=["accuracy"])
    return model
