import React, { useState, useEffect, useRef } from 'react';
import { ChevronUp, ChevronDown, ChevronLeft, ChevronRight, RotateCcw, Zap, Target, Info, Edit3 } from 'lucide-react';

function App() {
  const [envState, setEnvState] = useState({
    robot: { x: 2, y: 2, direction: 'north' },
    grid: [],
    gridSize: { width: 5, height: 5 }
  });
  
  const [isLoading, setIsLoading] = useState(false);
  const [showLoader, setShowLoader] = useState(false);
  const loaderTimerRef = useRef(null);
  const [message, setMessage] = useState('');
  const [apiUrl] = useState('http://localhost:8080/api');
  const [isConnected, setIsConnected] = useState(false);

  const [showConfig, setShowConfig] = useState(false);
  const [gridConfig, setGridConfig] = useState({ width: 5, height: 5 });

  const [isDynamicMode, setIsDynamicMode] = useState(false);

  const [showDynamicInfo, setShowDynamicInfo] = useState(false);

  const [isObstacleEditMode, setIsObstacleEditMode] = useState(false);
  
  const wsRef = useRef(null);
  const messageTimerRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const reconnectAttemptsRef = useRef(0);

  useEffect(() => {
    const connectWebSocket = () => {
      try {
        const ws = new WebSocket('ws://localhost:8080');

        ws.onopen = () => {
          console.log('WebSocket connected');
          setIsConnected(true);
          reconnectAttemptsRef.current = 0;
        };

        ws.onclose = () => {
          console.log('WebSocket disconnected');
          setIsConnected(false);
          
          // Attempt to reconnect automatically
          if (reconnectAttemptsRef.current < 5) {
            reconnectAttemptsRef.current += 1;
            reconnectTimerRef.current = setTimeout(() => {
              console.log(`Reconnection attempt ${reconnectAttemptsRef.current}`);
              connectWebSocket();
            }, 2000);
          }
        };

        ws.onerror = (error) => {
          console.error('WebSocket error:', error);
          setIsConnected(false);
        };

        ws.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data);
            // Update the status when you receive data from the server
            if (data.robot && data.grid) {
              if (Array.isArray(data.grid) && data.grid.length > 0) {
              setEnvState(data);
            }
            }
          } catch (error) {
            console.error('Error parsing WebSocket message:', error);
          }
        };

        wsRef.current = ws;
      } catch (error) {
        console.error('Failed to create WebSocket:', error);
        setIsConnected(false);
      }
    };

    connectWebSocket();

    // Cleanup on disconnection
    return () => {
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current);
      }
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  // Backup polling if websocket doesn't work
  useEffect(() => {
    let pollTimer;
    
    // If not connected via WebSocket, use polling as a fallback
    if (!isConnected) {
      pollTimer = setInterval(async () => {
        try {
          const response = await fetch(`${apiUrl}/env/status`);
          if (response.ok) {
            const data = await response.json();
            if (data.success && data.data) {
              setEnvState({
                robot: data.data.agent,
                grid: data.data.grid,
                gridSize: data.data.gridSize || { width: 5, height: 5 }
              });
            }
          }
        } catch (error) {
          console.error('Polling error:', error);
        }
      }, 2000);
    }

    return () => {
      if (pollTimer) {
        clearInterval(pollTimer);
      }
    };
  }, [isConnected, apiUrl]);

  const showMessage = (text) => {
    setMessage(text);
    
    if (messageTimerRef.current) {
      clearTimeout(messageTimerRef.current);
    }
    
    messageTimerRef.current = setTimeout(() => {
      setMessage('');
      messageTimerRef.current = null;
    }, 3000);
  };

  useEffect(() => {
    return () => {
      if (messageTimerRef.current) {
        clearTimeout(messageTimerRef.current);
      }
      if (loaderTimerRef.current) {
        clearTimeout(loaderTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const fetchInitialState = async () => {
      try {
        const response = await fetch(`${apiUrl}/env/status`);
        if (response.ok) {
          const data = await response.json();
          if (data.success && data.data) {
            setEnvState({
              robot: data.data.agent,
              grid: data.data.grid,
              gridSize: data.data.gridSize || { width: 5, height: 5 }
            });
          }
        }

        // Fetch dynamic mode status
        const dynamicResponse = await fetch(`${apiUrl}/config/dynamic`);
        if (dynamicResponse.ok) {
          const dynamicData = await dynamicResponse.json();
          if (dynamicData.success) {
            setIsDynamicMode(dynamicData.data.isDynamicMode);
          }
        }
      } catch (error) {
        console.error('Failed to fetch initial state:', error);
      }
    };

    fetchInitialState();
  }, [apiUrl]);

  const setMove = async (direction) => {
    if (isLoading) return;
    
    setIsLoading(true);

    loaderTimerRef.current = setTimeout(() => {
      setShowLoader(true);
    }, 300);
    
    try {
      const response = await fetch(`${apiUrl}/agent/move`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ direction })
      });

      const data = await response.json();
      
      if (response.ok && data.success) {
        showMessage(data.data.message);
        // If WebSocket is not connected, refresh manually
        if (!isConnected) {
          setEnvState(prev => ({
            ...prev,
            robot: data.data.agent
          }));
        }
      } else {
        showMessage(data.error || 'Movement failed');
      }
    } catch (error) {
      console.error('Move error:', error);
      showMessage('Connection error');
    } finally {
      if (loaderTimerRef.current) {
        clearTimeout(loaderTimerRef.current);
      }
      setIsLoading(false);
      setShowLoader(false);
    }
  };

  const cleanSpace = async () => {
    if (isLoading) return;
    
    setIsLoading(true);

    loaderTimerRef.current = setTimeout(() => {
      setShowLoader(true);
    }, 300);
    
    try {
      const response = await fetch(`${apiUrl}/env/clean`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' }
      });

      const data = await response.json();
      
      if (response.ok && data.success) {
        showMessage(data.data.message);
        // If WebSocket is not connected, refresh manually
        if (!isConnected) {
          const { x, y } = envState.robot;
          setEnvState(prev => {
            const newGrid = prev.grid.map(row => row.map(cell => ({...cell})));
            newGrid[y][x].dirty = false;
            newGrid[y][x].cleaned = true;
            return { ...prev, grid: newGrid };
          });
        }
      } else {
        showMessage(data.error || 'Cleaning failed');
      }
    } catch (error) {
      console.error('Clean error:', error);
      showMessage('Connection error');
    } finally {
      if (loaderTimerRef.current) {
        clearTimeout(loaderTimerRef.current);
      }
      setIsLoading(false);
      setShowLoader(false);
    }
  };

  const resetEnvironment = async () => {
    if (isLoading) return;
    
    setIsLoading(true);

    loaderTimerRef.current = setTimeout(() => {
      setShowLoader(true);
    }, 300);
    
    try {
      const response = await fetch(`${apiUrl}/reset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' }
      });

      const data = await response.json();
      
      if (response.ok && data.success) {
        showMessage('Environment reset');
        // Force fetch of updated status
        const statusResponse = await fetch(`${apiUrl}/env/status`);
        if (statusResponse.ok) {
          const statusData = await statusResponse.json();
          if (statusData.success && statusData.data) {
            setEnvState({
              robot: statusData.data.agent,
              grid: statusData.data.grid,
              gridSize: statusData.data.gridSize || { width: 5, height: 5 }
            });
          }
        }
      } else {
        showMessage('Reset failed');
      }
    } catch (error) {
      console.error('Reset error:', error);
      showMessage('Connection error');
    } finally {
      if (loaderTimerRef.current) {
        clearTimeout(loaderTimerRef.current);
      }
      setIsLoading(false);
      setShowLoader(false);
    }
  };

  const syncState = async () => {
    if (isLoading) return;
    
    setIsLoading(true);

    loaderTimerRef.current = setTimeout(() => {
      setShowLoader(true);
    }, 300);
    
    try {
      const response = await fetch(`${apiUrl}/env/status`);
      
      if (response.ok) {
        const data = await response.json();
        if (data.success && data.data) {
          setEnvState({
            robot: data.data.agent,
            grid: data.data.grid,
            gridSize: data.data.gridSize || { width: 5, height: 5 }
          });
          showMessage('Environment synchronized');
        }
      } else {
        showMessage('Synchronization failed');
      }
    } catch (error) {
      console.error('Sync error:', error);
      showMessage('Connection error');
    } finally {
      if (loaderTimerRef.current) {
        clearTimeout(loaderTimerRef.current);
      }
      setIsLoading(false);
      setShowLoader(false);
    }
  };

  const applyGridConfig = async () => {
    if (isLoading) return;
    
    setIsLoading(true);
    
    loaderTimerRef.current = setTimeout(() => {
      setShowLoader(true);
    }, 300);
    
    try {
      const response = await fetch(`${apiUrl}/config/grid`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          width: gridConfig.width, 
          height: gridConfig.height 
        })
      });

      const data = await response.json();
      
      if (response.ok && data.success) {
        setShowConfig(false);
        showMessage(`Grid resized to ${gridConfig.width}x${gridConfig.height}`);
        
        // Refresh status
        const statusResponse = await fetch(`${apiUrl}/env/status`);
        if (statusResponse.ok) {
          const statusData = await statusResponse.json();
          if (statusData.success && statusData.data) {
            setEnvState({
              robot: statusData.data.agent,
              grid: statusData.data.grid,
              gridSize: statusData.data.gridSize || gridConfig
            });
          }
        }
      } else {
        showMessage('Configuration failed');
      }
    } catch (error) {
      console.error('Config error:', error);
      showMessage('Connection error');
    } finally {
      if (loaderTimerRef.current) {
        clearTimeout(loaderTimerRef.current);
      }
      setIsLoading(false);
      setShowLoader(false);
    }
  };

  const toggleDynamicMode = async () => {
    if (isLoading) return;
    
    setIsLoading(true);
    
    loaderTimerRef.current = setTimeout(() => {
      setShowLoader(true);
    }, 300);
    
    try {
      const newMode = !isDynamicMode;
      const response = await fetch(`${apiUrl}/config/dynamic`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: newMode })
      });

      const data = await response.json();
      
      if (response.ok && data.success) {
        setIsDynamicMode(newMode);
        showMessage(newMode ? 'Dynamic mode enabled' : 'Dynamic mode disabled');
      } else {
        showMessage('Failed to toggle dynamic mode');
      }
    } catch (error) {
      console.error('Dynamic mode error:', error);
      showMessage('Connection error');
    } finally {
      if (loaderTimerRef.current) {
        clearTimeout(loaderTimerRef.current);
      }
      setIsLoading(false);
      setShowLoader(false);
    }
  };

  const getRobotSymbol = (direction) => {
    const symbols = {
      'north': '▲',
      'south': '▼',
      'east': '▶',
      'west': '◀'
    };
    return symbols[direction] || '●';
  };

  const renderGrid = () => {
    if (!envState.grid || envState.grid.length === 0) {
      return <div className="text-gray-500">Loading grid...</div>;
    }

    return (
      <div className="grid-container">
        {envState.grid.map((row, y) => (
          <div key={y} className="grid-row">
            {row.map((cell, x) => {
              const isRobotHere = envState.robot.x === x && envState.robot.y === y;
              
              let cellClasses = "grid-cell";
              
              if (cell.obstacle) {
                cellClasses += " cell-obstacle";
              } else if (cell.cleaned) {
                cellClasses += " cell-cleaned";
              } else if (cell.dirty) {
                cellClasses += " cell-dirty";
              } else {
                cellClasses += " cell-empty";
              }
              
              // Add edit mode styling
              if (isObstacleEditMode && !isRobotHere) {
                cellClasses += " cell-editable";
              }
              
              return (
                <div 
                  key={x} 
                  className={cellClasses}
                  onClick={() => {
                    if (isObstacleEditMode) {
                      toggleObstacle(x, y);
                    }
                  }}
                  style={isObstacleEditMode && !isRobotHere ? { cursor: 'pointer' } : {}}
                >
                  {cell.obstacle && <span className="cell-symbol">■</span>}
                  {cell.dirty && !cell.obstacle && <span className="cell-symbol">•</span>}
                  {cell.cleaned && !cell.obstacle && <span className="cell-symbol">✓</span>}
                  
                  {isRobotHere && (
                    <div className="robot-container">
                      <div className="robot-icon">
                        {getRobotSymbol(envState.robot.direction)}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        ))}
      </div>
    );
  };

  const toggleObstacle = async (x, y) => {
  if (isLoading) return;
  
  // Check if clicking on robot position
  if (envState.robot.x === x && envState.robot.y === y) {
    showMessage('Cannot place obstacle on robot position');
    return;
  }
  
  setIsLoading(true);

  loaderTimerRef.current = setTimeout(() => {
    setShowLoader(true);
  }, 300);
  
  try {
    const response = await fetch(`${apiUrl}/env/toggle-obstacle`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ x, y })
    });

    const data = await response.json();
    
    if (response.ok && data.success) {
      showMessage(data.data.message);
      // If WebSocket is not connected, refresh manually
      if (!isConnected) {
        setEnvState(prev => {
          const newGrid = prev.grid.map(row => row.map(cell => ({...cell})));
          newGrid[y][x].obstacle = data.data.isObstacle;
          if (data.data.isObstacle) {
            newGrid[y][x].dirty = false;
            newGrid[y][x].cleaned = false;
          }
          return { ...prev, grid: newGrid };
        });
      }
    } else {
      showMessage(data.error || 'Toggle obstacle failed');
    }
  } catch (error) {
    console.error('Toggle obstacle error:', error);
    showMessage('Connection error');
  } finally {
    if (loaderTimerRef.current) {
      clearTimeout(loaderTimerRef.current);
    }
    setIsLoading(false);
    setShowLoader(false);
  }
};

  return (
    <div className="min-h-screen bg-gray-100 p-6">
      <div className="max-w-7xl mx-auto">
        <div className="grid lg:grid-cols-3 gap-6">
          
          <div className="lg:col-span-2">
            <div className="bg-white rounded-lg shadow-sm p-6">
              <div className="flex items-center justify-between mb-6">
                <div>
                  <h1 className="text-2xl font-semibold text-gray-900">Robot Vacuum Simulator</h1>
                </div>
                <div className={`flex items-center space-x-2 px-3 py-1 rounded-full text-sm ${isConnected ? 'bg-green-100 text-green-800' : 'bg-yellow-100 text-yellow-800'}`}>
                  <div 
                    className={`w-2 h-2 rounded-full ${isConnected ? 'bg-green-500' : 'bg-yellow-500'}`}
                    style={isConnected ? {animation: 'pulse 2s infinite'} : {}}
                  ></div>
                  <span>{isConnected ? 'Online' : 'Offline'}</span>
                </div>
              </div>

              <div className="flex items-center justify-between mb-4">
                <h2 className="text-lg font-medium text-gray-900 flex items-center">
                  <Target className="w-5 h-5 mr-2 text-gray-600" />
                  Environment Grid
                </h2>
                <div className="text-sm text-gray-600">
                  Position: ({envState.robot.x}, {envState.robot.y}) 
                </div>
              </div>
              
              <div className="flex justify-center mb-4">
                <div className="inline-block p-4 border border-gray-200 rounded-lg bg-gray-50">
                  {renderGrid()}
                </div>
              </div>
              
              <div 
                className="grid gap-4 text-sm legend-container" 
                style={{gridTemplateColumns: 'repeat(4, minmax(0, 1fr))'}}
                role="list"
                aria-label="Grid legend"
              >
                <div className="flex items-center space-x-2" role="listitem">
                  <div 
                    className="legend-icon bg-blue-600"
                    aria-hidden="true"
                  >
                    <span className="text-white text-xs">▲</span>
                  </div>
                  <span className="text-gray-700">Robot</span>
                </div>
                <div className="flex items-center space-x-2" role="listitem">
                  <div 
                    className="legend-icon bg-amber-50 border-amber-300"
                    aria-hidden="true"
                  >
                    <span className="text-amber-700">•</span>
                  </div>
                  <span className="text-gray-700">Dirty</span>
                </div>
                <div className="flex items-center space-x-2" role="listitem">
                  <div 
                    className="legend-icon bg-green-50 border-green-300"
                    aria-hidden="true"
                  >
                    <span className="text-green-700">✓</span>
                  </div>
                  <span className="text-gray-700">Clean</span>
                </div>
                <div className="flex items-center space-x-2" role="listitem">
                  <div 
                    className="legend-icon bg-gray-700"
                    aria-hidden="true"
                  >
                    <span className="text-white text-xs">■</span>
                  </div>
                  <span className="text-gray-700">Obstacle</span>
                </div>
              </div>
              
            </div>  
          </div>
          
          <div className="lg:col-span-1">
            <div className="bg-white rounded-lg shadow-sm p-6">
              <h3 className="text-lg font-medium text-gray-900 mb-4">Controllers</h3>
              <div className="grid grid-cols-3 gap-2 w-32 mx-auto mb-4">
                <div></div>
                <button
                  onClick={() => setMove('north')}
                  disabled={showLoader}
                  className="p-2 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-lg border disabled:opacity-50"
                >
                  <ChevronUp className="w-4 h-4" />
                </button>
                <div></div>
                <button
                  onClick={() => setMove('west')}
                  disabled={showLoader}
                  className="p-2 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-lg border disabled:opacity-50"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <div></div>
                <button
                  onClick={() => setMove('east')}
                  disabled={showLoader}
                  className="p-2 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-lg border disabled:opacity-50"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
                <div></div>
                <button
                  onClick={() => setMove('south')}
                  disabled={showLoader}
                  className="p-2 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-lg border disabled:opacity-50"
                >
                  <ChevronDown className="w-4 h-4" />
                </button>
                <div></div>
              </div>
              
              <div className="space-y-2">
                <button
                  onClick={cleanSpace}
                  disabled={showLoader}
                  className="w-full flex items-center justify-center space-x-2 p-3 bg-green-600 hover:bg-green-700 text-white rounded-lg disabled:opacity-50"
                >
                  <Zap className="w-4 h-4" />
                  <span>Clean</span>
                </button>
                <button
                  onClick={syncState}
                  disabled={showLoader}
                  className="w-full flex items-center justify-center space-x-2 p-3 bg-gray-600 hover:bg-gray-700 text-white rounded-lg disabled:opacity-50"
                >
                  <RotateCcw className="w-4 h-4" />
                  <span>Sync State</span>
                </button>
                <button
                  onClick={resetEnvironment}
                  disabled={showLoader}
                  className="w-full flex items-center justify-center space-x-2 p-3 bg-gray-600 hover:bg-gray-700 text-white rounded-lg disabled:opacity-50"
                  style={{fontWeight: 500}}
                >
                  <RotateCcw className="w-4 h-4" />
                  <span>Reset Environment</span>
                </button>
                <button
                  onClick={() => setShowConfig(true)}
                  disabled={showLoader}
                  className="w-full flex items-center justify-center space-x-2 p-3 bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-50"
                  style={{fontWeight: 500}}
                >
                  <Target className="w-4 h-4" />
                  <span>Configure Grid</span>
                </button>
                <div className="relative">
                  <button
                    onClick={toggleDynamicMode}
                    disabled={showLoader}
                    className={`w-full flex items-center justify-center space-x-2 p-3 rounded-lg disabled:opacity-50 ${
                      isDynamicMode 
                        ? 'bg-orange-600 hover:bg-orange-700' 
                        : 'bg-purple-600 hover:bg-purple-700'
                    } text-white`}
                    style={{fontWeight: 500}}
                  >
                    <Zap className="w-4 h-4" />
                    <span>{isDynamicMode ? 'Disable' : 'Enable'} Dynamic Mode</span>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        setShowDynamicInfo(true);
                      }}
                      className="ml-1 p-0.5 hover:bg-white hover:bg-opacity-20 rounded-full transition-colors"
                      aria-label="Info about dynamic mode"
                    >
                      <Info className="w-3.5 h-3.5" />
                    </button>
                  </button>
                  
                  {isDynamicMode && (
                    <div className="mt-2 p-2 bg-orange-50 border border-orange-200 rounded-lg text-xs text-gray-700">
                      <div className="flex items-center justify-between">
                        <span><strong>Dynamic mode active</strong> - Updates every 20s</span>
                      </div>
                    </div>
                  )}
                </div>
                <button
                  onClick={() => setIsObstacleEditMode(!isObstacleEditMode)}
                  disabled={showLoader}
                  className={`w-full flex items-center justify-center space-x-2 p-3 rounded-lg disabled:opacity-50 ${
                    isObstacleEditMode 
                      ? 'bg-red-600 hover:bg-red-700' 
                      : 'bg-gray-600 hover:bg-gray-700'
                  } text-white`}
                  style={{fontWeight: 500}}
                >
                  <Edit3 className="w-4 h-4" />
                  <span>{isObstacleEditMode ? 'Exit Edit Mode' : 'Edit Obstacles'}</span>
                </button>

                {isObstacleEditMode && (
                  <div className="p-2 bg-red-50 border border-red-200 rounded-lg text-xs text-gray-700">
                    <div className="flex items-center">
                      <span><strong>Edit mode active</strong> - Click cells to toggle obstacles</span>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>

        </div>

        {message && (
          <div className="fixed bottom-6 right-6 bg-white shadow-lg rounded-lg p-4 border-l-4 border-blue-500">
            <p className="text-gray-800">{message}</p>
          </div>
        )}

        {showConfig && (
          <div 
            className="fixed bg-black bg-opacity-50 flex items-center justify-center" 
            style={{top: 0, left: 0, right: 0, bottom: 0, zIndex: 50}}
          >
            <div className="bg-white rounded-lg p-6 shadow-lg" style={{maxWidth: '400px', width: '90%'}}>
              <h3 className="text-lg font-semibold text-gray-900 mb-4">Configure Grid Size</h3>
              
              <div className="space-y-4">
                <div>
                  <label className="text-sm font-medium text-gray-700 mb-1" style={{display: 'block'}}>
                    Width (3-10)
                  </label>
                  <input
                    type="number"
                    min="3"
                    max="10"
                    value={gridConfig.width}
                    onChange={(e) => setGridConfig(prev => ({ ...prev, width: parseInt(e.target.value) || 5 }))}
                    className="w-full p-2 border border-gray-300 rounded-lg"
                  />
                </div>
                
                <div>
                  <label className="text-sm font-medium text-gray-700 mb-1" style={{display: 'block'}}>
                    Height (3-10)
                  </label>
                  <input
                    type="number"
                    min="3"
                    max="10"
                    value={gridConfig.height}
                    onChange={(e) => setGridConfig(prev => ({ ...prev, height: parseInt(e.target.value) || 5 }))}
                    className="w-full p-2 border border-gray-300 rounded-lg"
                  />
                </div>
                
                <div className="text-sm text-gray-600 bg-gray-50 p-3 rounded-lg">
                  New grid size: {gridConfig.width} × {gridConfig.height} = {gridConfig.width * gridConfig.height} cells
                </div>
              </div>
              
              <div className="flex space-x-2 mt-6">
                <button
                  onClick={() => setShowConfig(false)}
                  className="flex-1 p-2 bg-gray-200 hover:bg-gray-300 text-gray-700 rounded-lg"
                >
                  Cancel
                </button>
                <button
                  onClick={applyGridConfig}
                  disabled={gridConfig.width < 3 || gridConfig.width > 10 || gridConfig.height < 3 || gridConfig.height > 10}
                  className="flex-1 p-2 bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-50"
                >
                  Apply
                </button>
              </div>
            </div>
          </div>
        )}

        {showDynamicInfo && (
          <div 
            className="fixed bg-black bg-opacity-50 flex items-center justify-center" 
            style={{top: 0, left: 0, right: 0, bottom: 0, zIndex: 50}}
            onClick={() => setShowDynamicInfo(false)}
          >
            <div 
              className="bg-white rounded-lg p-6 shadow-lg" 
              style={{maxWidth: '500px', width: '90%'}}
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-lg font-semibold text-gray-900">Dynamic Mode Explained</h3>
                <button
                  onClick={() => setShowDynamicInfo(false)}
                  className="text-gray-400 hover:text-gray-600"
                >
                  ✕
                </button>
              </div>
              
              <div className="space-y-4 text-sm text-gray-700">
                <p>
                  Dynamic mode simulates a realistic, ever-changing environment to test how well your agent adapts to dynamic conditions.
                </p>
                
                <div className="bg-purple-50 border border-purple-200 rounded-lg p-3">
                  <h4 className="font-semibold text-purple-900 mb-2">🔄 What happens every 20 seconds:</h4>
                  <ul className="space-y-2 ml-4">
                    <li className="flex items-start">
                      <span className="mr-2">•</span>
                      <span><strong>Obstacles move:</strong> Each obstacle has a 20% chance to relocate to a random position</span>
                    </li>
                    <li className="flex items-start">
                      <span className="mr-2">•</span>
                      <span><strong>Cells get dirty:</strong> Each clean cell has a 30% chance to become dirty again</span>
                    </li>
                  </ul>
                </div>
                
                <div className="bg-orange-50 border border-orange-200 rounded-lg p-3">
                  <h4 className="font-semibold text-orange-900 mb-2">⚡ When cleaning a cell:</h4>
                  <ul className="space-y-2 ml-4">
                    <li className="flex items-start">
                      <span className="mr-2">•</span>
                      <span><strong>Random reinitialization:</strong> 40% chance the cell becomes dirty immediately after cleaning</span>
                    </li>
                  </ul>
                </div>
                
              </div>
              
              <button
                onClick={() => setShowDynamicInfo(false)}
                className="w-full mt-4 p-2 bg-gray-600 hover:bg-gray-700 text-white rounded-lg"
              >
                Got it!
              </button>
            </div>
          </div>
        )}

        {showLoader && (
          <div className="fixed bg-black bg-opacity-25 flex items-center justify-center" style={{top: 0, left: 0, right: 0, bottom: 0}}>
            <div className="bg-white rounded-lg p-6 shadow-lg">
              <div className="flex items-center space-x-3">
                <div className="animate-spin rounded-full border-blue-600" style={{width: '20px', height: '20px', borderWidth: '2px', borderTopColor: 'transparent', borderRightColor: '#2563eb', borderBottomColor: '#2563eb', borderLeftColor: '#2563eb'}}></div>
                <span className="text-gray-700">Processing...</span>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;