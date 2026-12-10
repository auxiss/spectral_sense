echo "installing app..."

python3 -m venv venv
./venv/bin/python3 -m pip install -r ./linux_requirements.txt


echo "echo 'stating app...'" > ./run.sh
echo "./venv/bin/python3 main.py" >> ./run.sh

clear
echo "app installed!"
echo ""
echo "	* run 'bash run.sh' to start."
echo ""
echo "	* all program assets are containd with in this folder. just delete to uninstall."

read -p "Press any key to continue..." -n1 -s
