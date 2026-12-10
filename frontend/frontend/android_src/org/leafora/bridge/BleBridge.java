package org.leafora.bridge;
import android.bluetooth.*;
import android.bluetooth.le.*;
import android.content.Context;
import java.util.UUID;
import java.util.concurrent.*;
import java.nio.charset.StandardCharsets;
public class BleBridge {
 static final UUID SERVICE=UUID.fromString("6e400001-b5a3-f393-e0a9-e50e24dcca9e"), RX=UUID.fromString("6e400002-b5a3-f393-e0a9-e50e24dcca9e"), TX=UUID.fromString("6e400003-b5a3-f393-e0a9-e50e24dcca9e"), CCC=UUID.fromString("00002902-0000-1000-8000-00805f9b34fb");
 final BlockingQueue<String> events=new LinkedBlockingQueue<>();
 volatile BluetoothGatt g; volatile BluetoothDevice device; volatile BluetoothGattCharacteristic rx;
 volatile CountDownLatch ready=new CountDownLatch(1), written; volatile boolean ok=false, writeOk=false;
 String buffer="";
 public String poll(int ms) throws InterruptedException {return events.poll(ms,TimeUnit.MILLISECONDS);}
 public void close(){if(g!=null){g.disconnect();g.close();g=null;}}
 public void open(Context ctx) throws Exception {
 BluetoothManager m=(BluetoothManager)ctx.getSystemService(Context.BLUETOOTH_SERVICE); BluetoothAdapter a=m.getAdapter(); if(a==null||!a.isEnabled())throw new Exception("Turn on Bluetooth");
 BluetoothLeScanner scanner=a.getBluetoothLeScanner(); if(scanner==null)throw new Exception("Bluetooth scanner unavailable"); CountDownLatch found=new CountDownLatch(1);
 ScanCallback scan=new ScanCallback(){public void onScanResult(int type,ScanResult r){ScanRecord rec=r.getScanRecord(); if(rec!=null && ((rec.getDeviceName()!=null && rec.getDeviceName().toUpperCase(java.util.Locale.ROOT).startsWith("LEAFORA")) || (rec.getServiceUuids()!=null && rec.getServiceUuids().contains(new android.os.ParcelUuid(SERVICE))))){device=r.getDevice();found.countDown();}} public void onScanFailed(int e){found.countDown();}};
 scanner.startScan(scan);try{found.await(10,TimeUnit.SECONDS);}finally{scanner.stopScan(scan);} if(device==null)throw new Exception("ESP32 not found");
 g=device.connectGatt(ctx,false,new BluetoothGattCallback(){
 public void onConnectionStateChange(BluetoothGatt x,int status,int state){if(status==0&&state==BluetoothProfile.STATE_CONNECTED){if(!x.discoverServices())ready.countDown();}else{ready.countDown();events.offer("stage=failed\nmessage=Bluetooth disconnected\nip=-\n");}}
 public void onServicesDiscovered(BluetoothGatt x,int status){BluetoothGattService s=x.getService(SERVICE);if(status!=0||s==null){ready.countDown();return;}rx=s.getCharacteristic(RX);BluetoothGattCharacteristic tx=s.getCharacteristic(TX);if(rx==null||tx==null||!x.setCharacteristicNotification(tx,true)){ready.countDown();return;}BluetoothGattDescriptor d=tx.getDescriptor(CCC);if(d==null){ready.countDown();return;}d.setValue(BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE);if(!x.writeDescriptor(d))ready.countDown();}
 public void onDescriptorWrite(BluetoothGatt x,BluetoothGattDescriptor d,int status){ok=status==0;ready.countDown();}
 public void onCharacteristicWrite(BluetoothGatt x,BluetoothGattCharacteristic c,int status){writeOk=status==0;if(written!=null)written.countDown();}
 public void onCharacteristicChanged(BluetoothGatt x,BluetoothGattCharacteristic c){receive(c.getValue());}
 },BluetoothDevice.TRANSPORT_LE);
 if(!ready.await(20,TimeUnit.SECONDS)||!ok)throw new Exception("BLE service or notifications unavailable");
 }
 synchronized void receive(byte[] b){buffer+=new String(b,StandardCharsets.UTF_8);while(true){int blank=buffer.indexOf("\n\n");if(blank>=0){events.offer(buffer.substring(0,blank+1));buffer=buffer.substring(blank+2);continue;}int i=buffer.indexOf("\nip=");if(i>=0){int end=buffer.indexOf('\n',i+4);if(end<0)break;events.offer(buffer.substring(0,end+1));buffer=buffer.substring(end+1);continue;}break;}}
 public void send(String text) throws Exception {byte[] b=text.getBytes(StandardCharsets.UTF_8);for(int i=0;i<b.length;i+=20){written=new CountDownLatch(1);writeOk=false;rx.setWriteType(BluetoothGattCharacteristic.WRITE_TYPE_DEFAULT);rx.setValue(java.util.Arrays.copyOfRange(b,i,Math.min(i+20,b.length)));if(!g.writeCharacteristic(rx)||!written.await(8,TimeUnit.SECONDS)||!writeOk)throw new Exception("BLE write failed");}}
}
