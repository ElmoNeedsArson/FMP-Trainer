// Usage: node train.js data_file.json
// Outputs: models/both/, models/front/, models/side/
const tf   = require('@tensorflow/tfjs-node');
const fs   = require('fs');
const path = require('path');

const dataFile = process.argv[2];
if (!dataFile) { console.error('Usage: node train.js <training_data.json>'); process.exit(1); }

console.log(`Loading ${dataFile}`);
const data = JSON.parse(fs.readFileSync(dataFile, 'utf8'));

const bothIn  = [], bothTgt  = [];
const frontIn = [], frontTgt = [];
const sideIn  = [], sideTgt  = [];

for (const preset of data.presets) {
  if (preset.skipped || preset.frames.length === 0) continue;
  const tgt = preset.quaternion; // [w, x, y, z]

  for (const frame of preset.frames) {
    if (frame.front && frame.side) {
      bothIn.push([...frame.front, ...frame.side]); bothTgt.push(tgt);
    }
    if (frame.front) { frontIn.push(frame.front); frontTgt.push(tgt); }
    if (frame.side)  { sideIn.push(frame.side);   sideTgt.push(tgt); }
  }
}

console.log(`Samples  both: ${bothIn.length}  front: ${frontIn.length}  side: ${sideIn.length}`);

function buildModel(inputSize) {
  return tf.sequential({
    layers: [
      tf.layers.dense({ inputShape: [inputSize], units: 128, activation: 'relu' }),
      tf.layers.batchNormalization(),
      tf.layers.dense({ units: 128, activation: 'relu' }),
      tf.layers.batchNormalization(),
      tf.layers.dense({ units: 64, activation: 'relu' }),
      tf.layers.dense({ units: 4 }), // raw quaternion, normalize at inference time
    ],
  });
}

function quatLoss(yTrue, yPred) {
  return tf.tidy(() => {
    const norm     = tf.maximum(tf.norm(yPred, 2, -1, true), 1e-8);
    const predNorm = tf.div(yPred, norm);
    const dot      = tf.sum(tf.mul(predNorm, yTrue), -1);
    return tf.mean(tf.sub(1.0, tf.square(tf.abs(dot))));
  });
}

async function trainModel(name, inputs, targets, inputSize) {
  if (inputs.length < 20) {
    console.log(`Skipping "${name}" — only ${inputs.length} samples (need >= 20)`);
    return;
  }

  console.log(`Training "${name}"  input: ${inputSize}  samples: ${inputs.length}`);

  const xs = tf.tensor2d(inputs);
  const ys = tf.tensor2d(targets);

  const model = buildModel(inputSize);
  model.compile({ optimizer: tf.train.adam(0.001), loss: quatLoss });

  await model.fit(xs, ys, {
    epochs: 250,
    batchSize: 32,
    validationSplit: 0.1,
    shuffle: true,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        if ((epoch + 1) % 25 === 0)
          console.log(`  Epoch ${String(epoch + 1).padStart(3)} / 250  loss: ${logs.loss.toFixed(5)}  val_loss: ${logs.val_loss.toFixed(5)}`);
      },
    },
  });

  const outDir = path.resolve(__dirname, 'models', name);
  await model.save(`file://${outDir}`);
  console.log(`Saved ${path.relative(process.cwd(), outDir)}/`);

  xs.dispose(); ys.dispose(); model.dispose();
}

async function main() {
  await trainModel('both',  bothIn,  bothTgt,  126);
  await trainModel('front', frontIn, frontTgt,  63);
  await trainModel('side',  sideIn,  sideTgt,   63);

  console.log('Done.');
}

main().catch(console.error);
