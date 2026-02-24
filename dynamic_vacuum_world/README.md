# Dynamic vacuum world - Agents' Environment

The project consists of a 2D simulation environment for vacuum cleaning robots, with configurable dimensions, featuring multiple obstacles and dirty cells. The environment can be set as static or dynamic: in the first case, the obstacles and dirt do not change; in the second case, every N seconds, the obstacles have a certain probability of changing position and the dirty cell has another probability of becoming dirty again once the robot has cleaned it.

## Installation

Go to **dynamic_vacuum_world** directory:
```bash
cd ./dynamic_vacuum_world
```

and install all dependencies:
```bash
npm run install:all
```

## Development

Go to **dynamic_vacuum_world** directory:

```bash
cd ./dynamic_vacuum_world
```
and launch one of the following commands:

```bash
npm run start:all

or

# with auto-reload
npm run dev:all
```

This will start:
- React frontend on http://localhost:3000
- Robot API backend on http://localhost:5000

## Available Scripts

- `npm run install:all` - Install all dependencies
- `npm run start:all` - Start frontend + backend without auto-reload
- `npm run dev:all` - Start frontend + backend in development mode (with nodemon)
- `npm start` - Start only frontend 
- `npm run start:api` - Start only backend
- `npm run build` - Build React app 