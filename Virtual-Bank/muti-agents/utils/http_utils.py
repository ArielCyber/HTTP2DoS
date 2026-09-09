"""
HTTP/2 utility functions for making API requests using pycurl.
This module provides a centralized way to make HTTP/2 requests across the application.
"""
import os
import json
import pycurl
import io
from dotenv import load_dotenv
from utils.logging_utils import SimulationLogger
from hashlib import sha1

# Ensure variables from .env are loaded
load_dotenv()

# Base URL for the Virtual Bank API
BASE_URL = os.getenv("VIRTUAL_BANK_API_URL", "https://api-localhost:444")

# Configuration for IP simulation
SIM_NET_PREFIX = os.getenv("SIM_NET_PREFIX", "172.21.0.")
SIM_NET_START = int(os.getenv("SIM_NET_START", "101")) 
SIM_NET_SIZE = int(os.getenv("SIM_NET_SIZE", "99"))  # 101..199 by default

def _persona_ip_for_username(username: str) -> str:
    if not username:
        return ""
    h = int(sha1(username.encode("utf-8")).hexdigest(), 16)
    last_octet = SIM_NET_START + (h % SIM_NET_SIZE)
    return f"{SIM_NET_PREFIX}{last_octet}"


class HTTP2Client:
    """
    HTTP/2 client using pycurl for consistent HTTP/2 communication.
    """
    
    @staticmethod
    def make_request(method: str, endpoint: str, data: dict = None, headers: list = None, 
                    verbose: bool = False, username: str = "", persona_ip: str | None = None) -> tuple:
        """
        Make an HTTP/2 request using pycurl.
        
        Args:
            method: HTTP method (GET, POST, PUT, PATCH, DELETE)
            endpoint: API endpoint (e.g., '/auth/login/')
            data: Request payload as dictionary
            headers: Additional headers as list of strings
            verbose: Enable verbose output for debugging
            username: Username for logging purposes
            
        Returns:
            tuple: (status_code, response_data)
        """
        response_buffer = io.BytesIO()
        c = pycurl.Curl()
        
        try:
            # Derive persona IP automatically if not provided
            if not persona_ip and username:
                persona_ip = _persona_ip_for_username(username)
            print(f'=== HTTP REQUEST DEBUG ===')
            print(f'username: {username}')
            print(f'persona_ip: {persona_ip}')
            print(f'Making request to: {BASE_URL}{endpoint}')
            print(f'BASE_URL from env: {BASE_URL}')
            # Basic setup - resolve hostname to IP to avoid DNS issues with interface binding
            url = f"{BASE_URL}{endpoint}"
            if "envoy:8080" in url:
                # Replace hostname with container IP to avoid DNS resolution issues when binding to specific IPs
                url = url.replace("envoy:8080", "172.21.0.100:8080")
                print(f"🔧 Resolved envoy hostname to IP: {url}")
            c.setopt(c.URL, url)
            c.setopt(c.HTTP_VERSION, pycurl.CURL_HTTP_VERSION_2_0)
            c.setopt(c.SSL_VERIFYPEER, 0)
            c.setopt(c.SSL_VERIFYHOST, 0)
            c.setopt(c.WRITEDATA, response_buffer)
            # Bind to the persona IP address for true network-level spoofing
            if persona_ip:
                try:
                    print(f"Attempting to bind to interface: {persona_ip}")
                    c.setopt(pycurl.INTERFACE, persona_ip)
                    print(f" Successfully bound to interface: {persona_ip}")
                except Exception as e:
                    print(f" Failed to bind to {persona_ip}: {e}")
                    print(f"Will use default container IP instead")
                    # Continue anyway - request will use default IP
            else:
                print(f"No persona_ip provided - using default container IP")

            # Enable verbose output to see HTTP version details
            if verbose:
                c.setopt(c.VERBOSE, 1)
            
            # Set headers
            curl_headers = ['Content-Type: application/json', 'Accept: application/json']
            if headers:
                curl_headers.extend(headers)
            # Also include persona hint header for proxy-based source binding (Envoy)
            if persona_ip:
                curl_headers.append(f"X-Persona-Ip: {persona_ip}")
            c.setopt(c.HTTPHEADER, curl_headers)
            
            # Set method and data
            if method == 'POST':
                c.setopt(c.POST, 1)
                if data:
                    c.setopt(c.POSTFIELDS, json.dumps(data))
            elif method == 'GET':
                pass  # Default
            elif method == 'PUT':
                c.setopt(c.CUSTOMREQUEST, 'PUT')
                if data:
                    c.setopt(c.POSTFIELDS, json.dumps(data))
            elif method == 'PATCH':
                c.setopt(c.CUSTOMREQUEST, 'PATCH')
                if data:
                    c.setopt(c.POSTFIELDS, json.dumps(data))
            elif method == 'DELETE':
                c.setopt(c.CUSTOMREQUEST, 'DELETE')
            
            # Execute request
            print(f"Executing {method} request...")
            c.perform()

            status_code = c.getinfo(c.RESPONSE_CODE)
            
            # Get the actual source IP used by curl
            try:
                local_ip = c.getinfo(pycurl.LOCAL_IP)
                local_port = c.getinfo(pycurl.LOCAL_PORT)
                print(f" Request completed with status: {status_code}")
                print(f"📡 Actual source IP used: {local_ip}:{local_port}")
            except:
                print(f" Request completed with status: {status_code}")
                print(f"📡 Could not determine source IP used")
            
            # Log the API request using structured logger
            if username:
                SimulationLogger.api_request(username, method, endpoint, status_code, "HTTP/2")
            
            # Parse response
            response_text = response_buffer.getvalue().decode()
            response_data = json.loads(response_text) if response_text else {}
            
            return status_code, response_data
            
        except Exception as e:
            print(f"HTTP request failed: {e}")
            raise e
        finally:
            c.close()
    
    @staticmethod
    def authenticate_user(username: str, password: str) -> tuple:
        """
        Authenticate a user and return auth headers.
        
        Args:
            username: Username for authentication
            password: Password for authentication
            
        Returns:
            tuple: (success, headers_list_or_error_message)
        """
        try:
            status_code, response_data = HTTP2Client.make_request(
                'POST', 
                '/auth/login/', 
                {"username": username, "password": password},
                username=username
            )
            
            if status_code == 200:
                token = response_data.get("access")
                if token:
                    return True, [f"Authorization: Bearer {token}"]
                else:
                    return False, "No access token in response"
            else:
                return False, f"Authentication failed: {status_code} - {response_data}"
                
        except Exception as e:
            return False, f"Authentication request failed: {str(e)}"
    
    @staticmethod
    def get_admin_headers() -> list:
        """
        Get authorization headers for admin operations using environment variables.
        
        Returns:
            list: Authorization headers
            
        Raises:
            RuntimeError: If admin credentials are not configured
        """
        admin_user = os.getenv("ADMIN_USERNAME")
        admin_pass = os.getenv("ADMIN_PASSWORD")
        
        if not admin_user or not admin_pass:
            raise RuntimeError("ADMIN_USERNAME/ADMIN_PASSWORD environment variables not set")
        
        success, headers_or_error = HTTP2Client.authenticate_user(admin_user, admin_pass)
        if success:
            return headers_or_error
        else:
            raise RuntimeError(f"Admin authentication failed: {headers_or_error}")


# Convenience functions for common patterns
def get_with_auth(endpoint: str, username: str, password: str) -> tuple:
    """Make an authenticated GET request."""
    success, headers_or_error = HTTP2Client.authenticate_user(username, password)
    if not success:
        raise Exception(headers_or_error)
    
    return HTTP2Client.make_request('GET', endpoint, headers=headers_or_error, username=username)


def post_with_auth(endpoint: str, data: dict, username: str, password: str) -> tuple:
    """Make an authenticated POST request."""
    success, headers_or_error = HTTP2Client.authenticate_user(username, password)
    if not success:
        raise Exception(headers_or_error)
    
    return HTTP2Client.make_request('POST', endpoint, data=data, headers=headers_or_error, username=username)


def put_with_auth(endpoint: str, data: dict, username: str, password: str) -> tuple:
    """Make an authenticated PUT request."""
    success, headers_or_error = HTTP2Client.authenticate_user(username, password)
    if not success:
        raise Exception(headers_or_error)
    
    return HTTP2Client.make_request('PUT', endpoint, data=data, headers=headers_or_error, username=username)


def patch_with_auth(endpoint: str, data: dict, username: str, password: str) -> tuple:
    """Make an authenticated PATCH request."""
    success, headers_or_error = HTTP2Client.authenticate_user(username, password)
    if not success:
        raise Exception(headers_or_error)
    
    return HTTP2Client.make_request('PATCH', endpoint, data=data, headers=headers_or_error, username=username)


def delete_with_auth(endpoint: str, username: str, password: str) -> tuple:
    """Make an authenticated DELETE request."""
    success, headers_or_error = HTTP2Client.authenticate_user(username, password)
    if not success:
        raise Exception(headers_or_error)
    
    return HTTP2Client.make_request('DELETE', endpoint, headers=headers_or_error, username=username)
