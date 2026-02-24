const express = require('express');
const cors = require('cors');
const bodyParser = require('body-parser');
const http = require('http');
const WebSocket = require('ws');

const app = express();
const PORT = 8080;

// Middleware
app.use(cors());
app.use(bodyParser.json());


// Default status
let robotState = {
  x: 2,
  y: 2,
  direction: 'north'
};

let grid = Array(5).fill(null).map(() => 
  Array(5).fill(null).map(() => ({
    dirty: Math.random() > 0.7,
    obstacle: Math.random() > 0.9,
    cleaned: false
  }))
);

// Dynamic environment settings
let isDynamicMode = false;
let dynamicInterval = null;
const DYNAMIC_UPDATE_INTERVAL = 20000; // 20 seconds

// API Endpoints

// GET /api/sensor/dirty 
// Returns the dirty status of the current cell
app.get('/api/sensor/dirty', (req, res) => {
  const { x, y } = robotState;
  res.json({ dirty: grid[y][x].dirty });
});

// GET /api/sensor/proximity
// Returns the available directions
app.get('/api/sensor/proximity', (req, res) => {
  const { x, y } = robotState;
  const gridSize = 5;
  const proximity = {
    north: (y > 0 && !grid[y - 1][x].obstacle),
    south: (y < gridSize - 1 && !grid[y + 1][x].obstacle),
    east: (x < gridSize - 1 && !grid[y][x + 1].obstacle),
    west: (x > 0 && !grid[y][x - 1].obstacle)
  };
  res.json(proximity);
});

// GET /api/env/status 
// Returns the environment status
app.get('/api/env/status', (req, res) => {
  try {
    res.json({
      success: true,
      data: {
        agent: robotState,
        grid: grid,
        gridSize: { width: 5, height: 5 }
      }
    });
  } catch (error) {
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

// POST /api/agent/move 
// Move the agent in the environment 
app.post('/api/agent/move', (req, res) => {
  try {
    const { direction } = req.body;
    
    if (!direction || !['north', 'south', 'east', 'west'].includes(direction)) {
      return res.status(400).json({
        success: false,
        error: 'Direction is invalid'
      });
    }

    const { x, y } = robotState;
    let newX = x;
    let newY = y;

    switch(direction) {
      case 'north':
        newY = y - 1;
        break;
      case 'south':
        newY = y + 1;
        break;
      case 'west':
        newX = x - 1;
        break;
      case 'east':
        newX = x + 1;
        break;
    }

    // Check grid bounds
    if (newX < 0 || newX >= 5 || newY < 0 || newY >= 5) {
      return res.status(400).json({
        success: false,
        error: 'Movement is invalid: outside the environment space'
      });
    }

    // Check obstacles
    if (grid[newY][newX].obstacle) {
      return res.status(400).json({
        success: false,
        error: 'Movement is blocked because of an obstacle'
      });
    }

    // Check current position
    robotState.x = newX;
    robotState.y = newY;
    robotState.direction = direction;

    res.json({
      success: true,
      data: {
        agent: robotState,
        message: `Robot moved towards ${direction}`
      }
    });

    broadcastState()
  } catch (error) {
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

// POST /api/env/clean 
// Clean the current robot cell
app.post('/api/env/clean', (req, res) => {
  try {
    const { x, y } = robotState;

    if (grid[y][x].obstacle) {
      return res.status(400).json({
        success: false,
        error: 'Impossible to clear an obstacle'
      });
    }

    const wasDirty = grid[y][x].dirty;

    // In dynamic mode, randomly reinitialize cleaned cells
    if (isDynamicMode) {
      // 40% chance of getting dirty again immediately
      if (Math.random() < 0.4) {
        grid[y][x].dirty = true;
        grid[y][x].cleaned = false;
      } else {
        grid[y][x].dirty = false;
        grid[y][x].cleaned = true;
      }
    } else {
      grid[y][x].dirty = false;
      grid[y][x].cleaned = true;
    }

    res.json({
      success: true,
      data: {
        position: { x, y },
        wasDirty: wasDirty,
        message: wasDirty ? 'Clean cell' : 'Cell already cleaned'
      }
    });

    broadcastState()
  } catch (error) {
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

// POST /api/config/grid
// Configure grid dimensions
app.post('/api/config/grid', (req, res) => {
  try {
    const { width, height } = req.body;
    
    if (!width || !height || width < 3 || width > 10 || height < 3 || height > 10) {
      return res.status(400).json({
        success: false,
        error: 'Invalid grid dimensions (must be between 3 and 10)'
      });
    }

    // Reset robot to center
    robotState = { 
      x: Math.floor(width / 2), 
      y: Math.floor(height / 2),
      direction: 'north'
    };
    
    // Create new grid with specified dimensions
    grid = Array(height).fill(null).map(() => 
      Array(width).fill(null).map(() => ({
        dirty: Math.random() > 0.7,
        obstacle: Math.random() > 0.9,
        cleaned: false
      }))
    );

    res.json({
      success: true,
      message: `Grid resized to ${width}x${height}`,
      data: {
        agent: robotState,
        gridSize: { width, height }
      }
    });

    broadcastState();
  } catch (error) {
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

// POST /api/config/dynamic
// Toggle dynamic environment mode
app.post('/api/config/dynamic', (req, res) => {
  try {
    const { enabled } = req.body;
    
    if (enabled) {
      startDynamicMode();
    } else {
      stopDynamicMode();
    }

    res.json({
      success: true,
      message: `Dynamic mode ${enabled ? 'enabled' : 'disabled'}`,
      data: {
        isDynamicMode: isDynamicMode
      }
    });
  } catch (error) {
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

// GET /api/config/dynamic
// Get current dynamic mode status
app.get('/api/config/dynamic', (req, res) => {
  res.json({
    success: true,
    data: {
      isDynamicMode: isDynamicMode,
      updateInterval: DYNAMIC_UPDATE_INTERVAL
    }
  });
});

// Reset endpoint 
app.post('/api/reset', (req, res) => {
  try {
    robotState = { x: 2, y: 2, direction: 'north' };
    
    grid = Array(5).fill(null).map(() => 
      Array(5).fill(null).map(() => ({
        dirty: Math.random() > 0.7,
        obstacle: Math.random() > 0.9,
        cleaned: false
      }))
    );

    res.json({
      success: true,
      message: 'Environment and robot reset'
    });

    broadcastState();
  } catch (error) {
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});


// POST /api/env/toggle-obstacle
// Toggle obstacle status on a specific cell
app.post('/api/env/toggle-obstacle', (req, res) => {
  try {
    const { x, y } = req.body;
    
    // Validate coordinates
    if (x === undefined || y === undefined) {
      return res.status(400).json({
        success: false,
        error: 'Coordinates x and y are required'
      });
    }

    const gridHeight = grid.length;
    const gridWidth = grid[0].length;

    // Check bounds
    if (x < 0 || x >= gridWidth || y < 0 || y >= gridHeight) {
      return res.status(400).json({
        success: false,
        error: 'Coordinates are outside the grid'
      });
    }

    // Cannot place obstacle on robot position
    if (robotState.x === x && robotState.y === y) {
      return res.status(400).json({
        success: false,
        error: 'Cannot place obstacle on robot position'
      });
    }

    // Toggle obstacle
    const wasObstacle = grid[y][x].obstacle;
    grid[y][x].obstacle = !wasObstacle;
    
    // Reset dirty/cleaned status when adding obstacle
    if (grid[y][x].obstacle) {
      grid[y][x].dirty = false;
      grid[y][x].cleaned = false;
    }

    res.json({
      success: true,
      data: {
        position: { x, y },
        isObstacle: grid[y][x].obstacle,
        message: grid[y][x].obstacle ? 'Obstacle added' : 'Obstacle removed'
      }
    });

    broadcastState();
  } catch (error) {
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

const server = http.createServer(app);
const wss = new WebSocket.Server({ server });

// Dynamic environment updates
function updateDynamicEnvironment() {
  if (!isDynamicMode) return;
  
  const height = grid.length;
  const width = grid[0].length;
  
  // 1. Move some obstacles (20% chance for each obstacle)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (grid[y][x].obstacle && Math.random() < 0.2) {
        // Remove current obstacle
        grid[y][x].obstacle = false;
        
        // Add new obstacle in random position (avoiding the robot)
        let newX, newY;
        let attempts = 0;
        do {
          newX = Math.floor(Math.random() * width);
          newY = Math.floor(Math.random() * height);
          attempts++;
        } while ((newX === robotState.x && newY === robotState.y) && attempts < 10);
        
        if (attempts < 10) {
          grid[newY][newX].obstacle = true;
          grid[newY][newX].dirty = false;
          grid[newY][newX].cleaned = false;
        }
      }
    }
  }
  
  // 2. Some clean cells become dirty (30% probability)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!grid[y][x].obstacle && grid[y][x].cleaned && Math.random() < 0.3) {
        grid[y][x].dirty = true;
        grid[y][x].cleaned = false;
      }
    }
  }
  
  broadcastState();
  console.log('Dynamic environment updated');
}

function startDynamicMode() {
  if (dynamicInterval) {
    clearInterval(dynamicInterval);
  }
  isDynamicMode = true;
  dynamicInterval = setInterval(updateDynamicEnvironment, DYNAMIC_UPDATE_INTERVAL);
  console.log('Dynamic mode started');
}

function stopDynamicMode() {
  isDynamicMode = false;
  if (dynamicInterval) {
    clearInterval(dynamicInterval);
    dynamicInterval = null;
  }
  console.log('Dynamic mode stopped');
}

// Status broadcast when changed 
function broadcastState() {
  const currentState = {
    robot: { ...robotState },
    grid: grid.map(row => row.map(cell => ({ ...cell }))),
    gridSize: { width: grid[0].length, height: grid.length }
  };
  
  const message = JSON.stringify(currentState);
  
  wss.clients.forEach((client) => {
    if (client.readyState === WebSocket.OPEN) {
      client.send(message);
    }
  });
}

wss.on('connection', (ws) => {
  console.log('Client WebSocket connected');
  
  // Send the current status to the new client
  const initialState = {
    robot: { ...robotState },
    grid: grid.map(row => row.map(cell => ({ ...cell }))),
    gridSize: { width: grid[0].length, height: grid.length }
  };
  ws.send(JSON.stringify(initialState));
  
  ws.on('close', () => {
    console.log('Client WebSocket disconnected');
  });
  
  ws.on('error', (error) => {
    console.error('WebSocket error:', error);
  });
});

server.listen(PORT, () => {
  console.log(`Robot API server with native WebSocket running on http://localhost:${PORT}`);
});