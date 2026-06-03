@echo off
title Alpaca Trading Bot
color 0A
echo ============================================
echo   Alpaca Factor Bot - Paper Trading
echo   Close this window to stop the bot
echo ============================================
echo.

cd /d C:\Users\Neel\Desktop\trade
set PATH=%PATH%;C:\Users\Neel\AppData\Local\Programs\Python\Python312

:loop
python bot.py
echo.
echo Bot stopped. Restarting in 5 seconds...
timeout /t 5 /nobreak
goto loop
