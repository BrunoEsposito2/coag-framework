#!/bin/bash
cd src && npm start dev &
cd robot-api && npm run dev &
wait