#!/bin/bash
# End to end with the libraries installed for the whole node, the way root installs them (/etc/ld.so.preload lists
# libpaod_host.so and libpaod_kvlend.so), emulated without root and without touching anyone else: a private user
# and mount namespace whose /etc carries that ld.so.preload (an overlay) and whose /dev/shm is its own. Inside it the
# daemon runs with --kv-lend CARD and the engine is started with its own command, nothing added (t_kvlend_e2e.sh, NODE=1).
# The outer namespace (mapped root) makes the mounts, as root's installation would; everything else runs in a nested one
# under the ordinary account, as on the node.
#   t_kvlend_node.sh CARD LABEL [GUEST_MIB] [GUEST_S] [BURST_N] [--no-guest]      (ENGINE=sglang as for t_kvlend_e2e.sh)
#   INNER=t_trainlend_e2e.sh t_kvlend_node.sh CARD LABEL ...                        (the training side, its own arguments)
set -u
C="$(cd "$(dirname "$0")/../.." && pwd)"; CARD=$1; L=$2
T=/tmp/paod-node-$L-$$; rm -rf $T; mkdir -p $T/up $T/work
U=$(id -u); G=$(id -g)
unshare -Urm --propagation private bash -s "$@" <<EOS
set -u
mount -t overlay overlay -o lowerdir=/etc,upperdir=$T/up,workdir=$T/work /etc || { echo "overlay on /etc failed"; exit 4; }
printf '%s\n%s\n' $C/build/libpaod_host.so $C/build/libpaod_kvlend.so > /etc/ld.so.preload
mount -t tmpfs -o size=16g,mode=1777 tmpfs /dev/shm || { echo "private /dev/shm failed"; exit 5; }
echo "== node: /etc/ld.so.preload = \$(tr '\n' ' ' < /etc/ld.so.preload)"
NODE=1 unshare --user --map-user=$U --map-group=$G bash $C/kvlend/tools/${INNER:-t_kvlend_e2e.sh} "\$@"
EOS
rc=$?
rm -rf $T
exit $rc
