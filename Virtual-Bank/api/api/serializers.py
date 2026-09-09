from rest_framework import serializers
from django.urls.resolvers import RegexPattern
import os

class URLSerializer(serializers.Serializer):
    # Define fields for pattern names and URLs
    def to_representation(self, instance):
        # Use external API URL for public-facing URLs
        external_api_url = os.environ.get('API_URL', 'https://api-localhost:444')
        current_domain = external_api_url.rstrip('/')
        
        urls = {}
        for pattern in instance:
            # if isinstance(pattern, RegexPattern):  # Checking for RegexPattern to avoid errors
            if hasattr(pattern, 'name'):
                urls[pattern.name] = f'{current_domain}/{pattern.pattern}'
            else:
                urls[str(pattern)] = f'{current_domain}/{pattern.pattern}'
        
        return urls
