const express = require('express');
const tf = require('@tensorflow/tfjs');
require('@tensorflow/tfjs-backend-cpu');
const multer = require('multer');
const cors = require('cors');
const fs = require('fs').promises; // Use promises version
const fsSync = require('fs'); // Keep sync version for checking
const path = require('path');
const sharp = require('sharp');

const app = express();
app.use(cors());
app.use(express.json());

// ===== FOLDERS =====
const UPLOADS_FOLDER = path.join(__dirname, 'uploads');
const MODEL_FOLDER = path.join(__dirname, 'model');

if (!fsSync.existsSync(UPLOADS_FOLDER)) {
  fsSync.mkdirSync(UPLOADS_FOLDER);
}

const upload = multer({ dest: UPLOADS_FOLDER });
app.use('/model', express.static(MODEL_FOLDER));

// ===== LOAD MODEL =====
let model;

async function loadModel() {
  try {
    console.log('Loading model...');
    model = await tf.loadLayersModel('http://localhost:3000/model/model.json');
    console.log('✓ Model loaded successfully!');
    model.summary();
  } catch (err) {
    console.error('✗ Error loading model:', err.message);
  }
}

// Helper function to safely delete file (async with retry)
async function safeDeleteFile(filePath, retries = 3) {
  for (let i = 0; i < retries; i++) {
    try {
      // Wait a bit before attempting deletion
      await new Promise(resolve => setTimeout(resolve, 200 * (i + 1)));
      
      if (fsSync.existsSync(filePath)) {
        await fs.unlink(filePath);
        console.log(`✓ Deleted: ${path.basename(filePath)}`);
        return;
      }
    } catch (err) {
      if (i === retries - 1) {
        console.warn(`⚠ Could not delete: ${path.basename(filePath)} (will be cleaned up later)`);
      }
    }
  }
}

// ===== ROUTES =====
app.get('/', (req, res) => {
  res.send('Solar Panel Cleaning Backend is running!');
});

app.get('/status', (req, res) => {
  res.json({
    status: 'running',
    modelLoaded: model !== undefined,
    timestamp: new Date().toISOString()
  });
});

app.post('/predict', upload.single('image'), async (req, res) => {
  if (!model) {
    return res.status(503).json({ 
      status: 'error', 
      message: 'Model not loaded yet.' 
    });
  }
  
  if (!req.file) {
    return res.status(400).json({ 
      status: 'error', 
      message: 'No image uploaded' 
    });
  }

  const uploadedFilePath = req.file.path;
  let tensor;
  let prediction;
  
  try {
    console.log(`\n--- Processing: ${req.file.originalname} ---`);
    
    // Read file completely into buffer (prevents file locking)
    const fileBuffer = await fs.readFile(uploadedFilePath);
    
    // Process image from memory buffer
    const imageBuffer = await sharp(fileBuffer)
      .resize(224, 224)
      .raw()
      .toBuffer();
    
    // Create tensor
    tensor = tf.tensor3d(new Uint8Array(imageBuffer), [224, 224, 3])
      .expandDims(0)
      .toFloat()
      .div(255.0);
    
    // Predict
    prediction = model.predict(tensor);
    const score = (await prediction.data())[0];
    
    // Determine label
    const label = score > 0.5 ? 'clean' : 'dusty';
    
    console.log(`Raw Score: ${score.toFixed(4)}`);
    console.log(`Label: ${label.toUpperCase()}`);
    
    // Prepare response
    const response = { 
      status: 'success', 
      label: label,
      confidence: parseFloat(score.toFixed(4)),
      message: `The solar panel appears to be ${label}`
    };
    
    // Send response FIRST
    res.json(response);
    
    console.log(`-----------------------------------\n`);
    
    // THEN cleanup (after response is sent)
    if (tensor) tensor.dispose();
    if (prediction) prediction.dispose();
    
    // Delete file asynchronously (don't await, let it happen in background)
    safeDeleteFile(uploadedFilePath).catch(() => {});
    
  } catch (err) {
    console.error('Prediction error:', err);
    
    // Cleanup on error
    if (tensor) tensor.dispose();
    if (prediction) prediction.dispose();
    
    // Try to delete file
    safeDeleteFile(uploadedFilePath).catch(() => {});
    
    res.status(500).json({ 
      status: 'error', 
      message: err.message 
    });
  }
});

// Cleanup old files on startup
async function cleanupOldUploads() {
  try {
    const files = await fs.readdir(UPLOADS_FOLDER);
    let cleaned = 0;
    
    for (const file of files) {
      const filePath = path.join(UPLOADS_FOLDER, file);
      try {
        await fs.unlink(filePath);
        cleaned++;
      } catch (err) {
        // Ignore errors
      }
    }
    
    if (cleaned > 0) {
      console.log(`Cleaned up ${cleaned} old file(s)`);
    }
  } catch (err) {
    // Ignore
  }
}

// Periodic cleanup (every 5 minutes)
setInterval(async () => {
  try {
    const files = await fs.readdir(UPLOADS_FOLDER);
    const now = Date.now();
    
    for (const file of files) {
      const filePath = path.join(UPLOADS_FOLDER, file);
      try {
        const stats = await fs.stat(filePath);
        const age = now - stats.mtimeMs;
        
        // Delete files older than 5 minutes
        if (age > 5 * 60 * 1000) {
          await fs.unlink(filePath);
          console.log(`Cleaned up old file: ${file}`);
        }
      } catch (err) {
        // Ignore errors
      }
    }
  } catch (err) {
    // Ignore
  }
}, 5 * 60 * 1000); // Every 5 minutes

// ===== START SERVER =====
const PORT = 3000;
const server = app.listen(PORT, async () => {
  console.log('\n================================');
  console.log(`Server: http://localhost:${PORT}`);
  console.log('================================\n');
  
  // Clean up old uploads
  await cleanupOldUploads();
  
  await loadModel();
  
  console.log('\n================================');
  console.log('Ready for predictions!');
  console.log('Tip: Files are auto-cleaned every 5 min');
  console.log('================================\n');
});

process.on('SIGINT', () => {
  console.log('\nShutting down...');
  server.close(() => {
    console.log('Server stopped');
    process.exit(0);
  });
});