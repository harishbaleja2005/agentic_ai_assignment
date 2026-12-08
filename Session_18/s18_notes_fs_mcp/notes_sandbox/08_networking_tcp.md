# TCP Reliable Transport
TCP establishes connections using a three-way handshake: SYN, SYN-ACK, and ACK.
Sequence numbers and cumulative acknowledgements guarantee ordered, lossless delivery.
Flow control uses a sliding receive window to prevent overwhelming slow receivers.
Congestion control algorithms like CUBIC adjust the congestion window on packet loss.
