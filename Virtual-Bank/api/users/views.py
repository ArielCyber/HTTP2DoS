from .serializers import UserSerializer
from .models import User
from rest_framework import permissions, generics, status
from rest_framework.exceptions import AuthenticationFailed
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.tokens import RefreshToken
from notifications.utils import process_notifications
from .utils import get_client_ip
import datetime
import os

from rest_framework_simplejwt.views import (
    TokenObtainPairView,
    TokenRefreshView,
    TokenVerifyView,
)

from dotenv import load_dotenv

load_dotenv()


class UserList(generics.ListCreateAPIView):
    queryset = User.objects.all()
    serializer_class = UserSerializer
    permission_classes = [permissions.IsAdminUser]

    def create(self, request, *args, **kwargs):
        user_ip = get_client_ip(request)

        request.data["ip_address"] = user_ip
        response = super().create(request, *args, **kwargs)

        return response


class UserDetail(generics.RetrieveUpdateDestroyAPIView):
    queryset = User.objects.all()
    serializer_class = UserSerializer
    permission_classes = [permissions.IsAdminUser]

class UserGet(generics.RetrieveAPIView):
    serializer_class = UserSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_object(self):
        return self.request.user


class UserUpdate(generics.UpdateAPIView):
    print('Starting UserUpdate')
    queryset = User.objects.all()
    serializer_class = UserSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_object(self):
        """Return the current authenticated user so no PK is required in the URL."""
        return self.request.user

    def update(self, request, *args, **kwargs):
        try:
            user = self.request.user

            password = request.data.get("password")

            # Enforce presence of username, email, and password for any profile update
            if not request.data.get("username") or not request.data.get("email") or not password:
                return Response(
                    {"error": "username, email and password required"},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            # Verify current password before allowing update
            print('password verification for', user.username)
            if not user.check_password(password):
                raise AuthenticationFailed("Invalid password")
            # notification
            notification_message = "Your profile information has been successfully updated. Your changes are now reflected in your profile."
            process_notifications(user, "user_notification", notification_message)
            return super().update(request, *args, **kwargs)
        except Exception as e:
            print('error',e)
            return Response(
                {"error": "failed to update profile"},
                status=status.HTTP_400_BAD_REQUEST,
            )

class UserCreate(generics.CreateAPIView):
    queryset = User.objects.all()
    serializer_class = UserSerializer
    permission_classes = [permissions.AllowAny]
    authentication_classes = []
    user_ip = None

    def create(self, request, *args, **kwargs):
        self.user_ip = get_client_ip(request)
        response = super().create(request, *args, **kwargs)

        return response

    def perform_create(self, serializer):
        serializer.save(ip_address=self.user_ip)

        # notification
        notification_message = f"{serializer.validated_data['first_name']} {serializer.validated_data['last_name']} has joined the system"
        process_notifications("admin", "user_notification", notification_message)


class Login(TokenObtainPairView):
    def post(self, request, *args, **kwargs):
        response = super().post(request, *args, **kwargs)
        
        access_token = response.data.get("access")
        refresh_token = response.data.get("refresh")
        
        if access_token:
            response.set_cookie("vb_token", access_token, httponly=True, secure=True, samesite='None')
            response.set_cookie("vb_rtoken", refresh_token, httponly=True, secure=True, samesite='None')

        return response


class RefreshTokenView(TokenRefreshView):
    def post(self, request, *args, **kwargs):
        response = super().post(request, *args, **kwargs)
        access_token = response.data.get("access")
        refresh_token = response.data.get("refresh")

        if access_token:
            response.set_cookie("vb_token", access_token, httponly=True, secure=True, samesite='None')
            response.set_cookie("vb_rtoken", refresh_token, httponly=True, secure=True, samesite='None')

        return response


class Logout(APIView):
    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        try:
            refresh_token = request.COOKIES.get("vb_rtoken")
            token = RefreshToken(refresh_token)
            token.blacklist()
            
            response = Response({"details": "success"})
            
            response.delete_cookie('vb_token')
            response.delete_cookie('vb_rtoken')
            
            return response
        except Exception as e:
            return Response({"details": "failed"})
