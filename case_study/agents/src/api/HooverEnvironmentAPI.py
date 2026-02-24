from typing import Dict, Optional, Literal
from dataclasses import dataclass
import aiohttp
import logging

# Type definitions
DirectionType = Literal['north', 'south', 'east', 'west']

@dataclass
class Position:
    x: int
    y: int

@dataclass
class ActionResult:
    success: bool
    message: str
    position: Optional[Position] = None
    data: Optional[Dict] = None


class HooverEnvAPI:
    """
    Class enabling communication with robot environment REST API
    """
    
    # API Endpoints
    ENDPOINTS = {
        'status': '/env/status',
        'dirty': '/sensor/dirty',
        'proximity': '/sensor/proximity',
        'move': '/agent/move',
        'clean': '/env/clean'
    }
    
    VALID_DIRECTIONS = {'north', 'south', 'east', 'west'}
    
    def __init__(self, base_url: str = "http://localhost:8080/api"):
        self.base_url = base_url
        self.session = None
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"API Client initialized for: {self.base_url}")

    async def __aenter__(self):
        """Context manager entry"""
        await self._get_session()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        await self.close()

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session with timeout"""
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=30)
            self.session = aiohttp.ClientSession(timeout=timeout)
        return self.session

    async def close(self):
        """Close the aiohttp session"""
        if self.session and not self.session.closed:
            await self.session.close()
            self.logger.info("API Client session closed")

    async def _make_request(
        self, 
        method: str, 
        endpoint: str, 
        **kwargs
    ) -> Optional[Dict]:
        """
        Unified request handler with consistent error handling
        
        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint path
            **kwargs: Additional arguments for the request
            
        Returns:
            Response data as dict or None on error
        """
        try:
            session = await self._get_session()
            url = f"{self.base_url}{endpoint}"
            
            async with session.request(method, url, **kwargs) as response:
                response.raise_for_status()
                return await response.json()
                
        except aiohttp.ClientResponseError as e:
            self.logger.error(f"HTTP {e.status} error on {endpoint}: {e.message}")
            return None
        except aiohttp.ClientError as e:
            self.logger.error(f"Request error on {endpoint}: {e}")
            return None
        except Exception as e:
            self.logger.error(f"Unexpected error on {endpoint}: {e}")
            return None

    async def agent_position(self) -> Dict:
        """
        Get current agent position
        """
        data = await self._make_request('GET', self.ENDPOINTS['status'])
        
        if data and data.get('success') and 'data' in data:
            agent_data = data['data'].get('agent')
            if agent_data:
                return {'x': agent_data['x'], 'y': agent_data['y']}
        
        return None

    async def dirty_sensor(self) -> Dict:
        """
        Check if current cell is dirty
        """
        data = await self._make_request('GET', self.ENDPOINTS['dirty'])
        return data if data else {"error": "Failed to read dirty sensor"}

    async def proximity_sensor(self) -> Dict:
        """
        Check valid directions for movement
        """
        data = await self._make_request('GET', self.ENDPOINTS['proximity'])
        return data if data else {"error": "Failed to read proximity sensor"}

    async def move_agent(self, direction: DirectionType) -> str:
        """
        Move the agent in a specific direction
        """
        try:
            api_direction = direction.lower()
            payload = {"direction": api_direction}
            
            data = await self._make_request(
                'POST',
                self.ENDPOINTS['move'],
                json=payload,
                headers={'Content-Type': 'application/json'}
            )
            
            if data and data.get('success'):
                robot_pos = data['data']['agent']
                result = f"Moved to [{robot_pos['x']}, {robot_pos['y']}]"
                self.logger.info(result)
                return result
            else:
                error_msg = data.get('error', 'Unknown error') if data else 'Request failed'
                message = f"Movement to {api_direction} failed: {error_msg}"
                self.logger.warning(message)
                return message
                
        except ValueError as e:
            message = str(e)
            self.logger.error(message)
            return message
        except Exception as e:
            message = f"Movement error: {e}"
            self.logger.error(message)
            return message

    async def clean_current_cell(self) -> str:
        """
        Clean the current cell
        """
        try:
            data = await self._make_request(
                'POST',
                self.ENDPOINTS['clean'],
                headers={'Content-Type': 'application/json'}
            )
            
            if data and data.get('success'):
                pos = data['data']['position']
                was_dirty = data['data']['wasDirty']
                
                if was_dirty:
                    result = f"Cell [{pos['x']}, {pos['y']}] cleaned!"
                else:
                    result = f"Cell [{pos['x']}, {pos['y']}] was already clean!"
                
                self.logger.info(result)
                return result
            else:
                error_msg = data.get('error', 'Unknown error') if data else 'Request failed'
                message = f"Cleaning failed: {error_msg}"
                self.logger.warning(message)
                return message
                
        except Exception as e:
            message = f"Cleaning error: {e}"
            self.logger.error(message)
            return message