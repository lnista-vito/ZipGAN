import matplotlib.pyplot as plt
import numpy as np


f1 = open("Dnsavg_Energy.txt",'r')
a = [float((x.split('\n'))[0]) for x in f1.readlines()]
f1.close()
a1 = np.array(a)

f1 = open("Fortavg_Energy_box8.txt",'r')
a = [float((x.split('\n'))[0]) for x in f1.readlines()]
f1.close()
a2 = np.array(a)

f1 = open("Pyavg_Energy_box8.txt",'r')
a = [float((x.split('\n'))[0]) for x in f1.readlines()]
f1.close()
a3 = np.array(a)


plt.rcParams.update({'font.size': 18})
plt.Figure()
plt.figure(figsize=(12,8))
plt.loglog(a1, 'k-', label = 'DNS',linewidth=1.5)
plt.loglog(a2, 'r.-', label = 'Box_Fortran',linewidth=2)
plt.loglog(a3, 'b--', label = 'Box_Python',linewidth=2)
plt.title('Energy Spectra (FS - 8)')
plt.xlabel('k')
plt.ylabel('E(k)')
#plt.ylim([10**(-15),50])        #Set custom range for y-axis
plt.legend()
plt.savefig("Spectra_comparison_box8.png")
